# ruff: noqa: E402
"""05E: a toy E4B trained by the real GRPO trainer, stopped in the middle of a batch."""

import contextlib
import json

import pytest

pytest.importorskip("trl", reason="needs the parity group")
pytestmark = pytest.mark.trainer

import torch
import transformers
from grpotoy import config, first_letter, loader, parent_adapter, prompt_set, scored
from safetensors.torch import load_file
from temper_train import grpo
from temper_train.checkpoint import complete_steps, restore_latest
from temper_train.data.curriculum import NothingToPractiseError
from temper_train.exits import DONE, INTERRUPTED, PLANNED_STOP
from temper_train.identity import IncompatibleRunError
from temper_train.parents import WEIGHTS, adapter_state
from temper_train.rewards import reward_identity
from temper_train.scratch.dpo_loss import token_log_probs
from temper_train.scratch.grpo_math import clipped_surrogate, dapo_loss, group_advantages
from temper_train.smoke import StopFlag
from temper_train.store import LocalStore
from temper_train.trace import compare, read_trace
from trainkit import toy_families


@pytest.fixture(scope="module")
def family(tmp_path_factory):
    return toy_families(tmp_path_factory.mktemp("families"))["gemma-4-e4b"]


@pytest.fixture(scope="module")
def data(family):
    return prompt_set(family)


@pytest.fixture(scope="module")
def parent(tmp_path_factory, family):
    return parent_adapter(tmp_path_factory.mktemp("parent"), family)


def leg(root, data, parent, attempt, settings=None, **options):
    code = grpo.run_grpo(
        settings or config(),
        data,
        LocalStore(root / "store", "r"),
        loader=options.pop("loader", None) or loader(data.family, parent),
        attempt_id=attempt,
        output_dir=root / attempt,
        resume=options.pop("resume", True),
        scorer=options.pop("scorer", first_letter),
        **options,
    )
    path = root / attempt / "trace.jsonl"
    return code, read_trace(path) if path.exists() else []


def lines(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def adapter(root, settings, data):
    identity = settings.identity(data.ids_sha256, data.family.digests)
    identity["reward"] = reward_identity(settings.reward)
    restored = restore_latest(LocalStore(root / "store", "r"), root / "final", identity)
    return restored.step, load_file(restored.directory / WEIGHTS)


class Spy(transformers.TrainerCallback):
    """Recomputes each update from plain logits of the undivided batch, without any TRL code."""

    def __init__(self, data):
        self.data, self.errors, self.batches = data, [], []

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        rollouts = self.trainer.rollouts
        pad = self.data.family.token_id(self.data.family.spec.pad)
        rows = [(self.data.tokens[r.prompt_id], r.tokens, r.truncated) for r in rollouts]
        width = max(len(p) + len(c) for p, c, _ in rows)
        ids = torch.full((len(rows), width), pad)
        labels = torch.full((len(rows), width), -100)
        for i, (prompt, completion, cut) in enumerate(rows):
            ids[i, : len(prompt) + len(completion)] = torch.tensor(prompt + completion)
            if not cut:
                labels[i, len(prompt) : len(prompt) + len(completion)] = torch.tensor(completion)
        attention = (
            torch.arange(width) < torch.tensor([[len(p) + len(c)] for p, c, _ in rows])
        ).long()
        values, scored_tokens = token_log_probs(
            model(input_ids=ids, attention_mask=attention).logits, labels
        )
        size = len(rollouts) // 2
        totals = torch.tensor([r.score.total for r in rollouts]).double()
        advantages = group_advantages(totals, size)
        ratios = torch.exp(values - values.detach())
        result = dapo_loss(clipped_surrogate(ratios, advantages.float()), scored_tokens)
        named = {n: p for n, p in model.named_parameters() if p.requires_grad}
        if result.loss is None or not advantages.any():
            assert all(p.grad is None or p.grad.abs().max() == 0 for p in named.values())
            return
        grads = torch.autograd.grad(result.loss, list(named.values()))
        for grad, parameter in zip(grads, named.values(), strict=True):
            self.errors.append(float((grad - parameter.grad).abs().max()))
            self.batches.append(float(grad.abs().max()))


@pytest.fixture(scope="module")
def control(tmp_path_factory, data, parent):
    root = tmp_path_factory.mktemp("control")
    code, trace = leg(root, data, parent, "c1")
    assert code == DONE
    return root, trace


def test_every_update_equals_the_scratch_math_on_the_whole_batch(data, parent, tmp_path):
    spy = Spy(data)
    original = grpo.make_trainer

    def remember(*args, **kwargs):
        spy.trainer = original(*args, **kwargs)
        return spy.trainer

    unclipped = {"name": "adamw_torch", "learning_rate": 0.02, "max_grad_norm": 1e9}
    settings = config(optimizer=unclipped)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(grpo, "make_trainer", remember)
        leg(tmp_path, data, parent, "a1", settings, callbacks=[spy], stop_after=4)
    assert len(spy.errors) > 50 and max(spy.batches) > 1e-3
    # Float32, and the trainer pads on the left where the check pads on the right.
    assert max(spy.errors) < 1e-4


def test_the_trace_explains_every_update(control, data):
    root, trace = control
    settings = config()
    assert [row["update"] for row in trace] == list(range(1, 7))
    rollouts = lines(root / "c1" / "rollouts.jsonl")
    assert len(rollouts) == 6 * settings.effective_batch
    for row in trace:
        mine = [r for r in rollouts if r["update"] == row["update"]]
        assert [r["prompt_id"] for r in mine] == [n for n in row["input_ids"] for _ in range(4)]
        assert [r["slot"] for r in mine] == [0, 1, 2, 3] * 2
        counted = sum(r["tokens"] for r in mine if not r["truncated"])
        assert row["counted_tokens"] == counted
        assert row["reward"] == pytest.approx(sum(r["total"] for r in mine) / 8)
        assert row["policy_step"] == row["update"] - 1, "sampled by the policy it updates"
        for group in (mine[:4], mine[4:]):
            assert sum(r["advantage"] for r in group) == pytest.approx(0, abs=1e-5)
    found = json.loads((root / "c1" / "review-000002.json").read_text("utf-8"))
    assert found["step"] == 2 and len(found["sampled"]) == 3


def test_the_curriculum_is_screened_with_the_current_policy(control):
    root, trace = control
    rows = lines(root / "c1" / "curriculum.jsonl")
    opened = [row for row in rows if "admitted" in row]
    assert opened[0]["update"] == 0 and len(opened) >= 2
    assert [row["update"] for row in opened[1:]] == [row["until"] for row in opened[:-1]]
    assert all(sum(row["successes"].values()) == 6 for row in rows if "successes" in row)
    saved = json.loads(
        LocalStore(root / "store", "r").read_bytes("checkpoints/step-000006/curriculum.json")
    )
    used = [name for epoch in saved["epochs"] for name in epoch["order"]]
    assert used[: 6 * 2] == [name for row in trace for name in row["input_ids"]]


def assert_same(control, root, legs, data):
    first, trace = control
    joined = [row for rows in legs for row in rows]
    result = compare(trace, joined, first=1, last=len(trace), tolerance=1e-6)
    assert result.passed, result.as_dict()
    for key in ("reward", "generation_seed", "counted_tokens", "epoch"):
        assert [row[key] for row in joined] == [row[key] for row in trace], key
    left, right = adapter(first, config(), data), adapter(root, config(), data)
    assert left[0] == right[0] == 6
    assert max(float((left[1][k] - right[1][k]).abs().max()) for k in left[1]) <= 1e-6


def test_a_planned_stop_and_a_signal_continue_exactly(control, data, parent, tmp_path):
    code, first = leg(tmp_path / "stop", data, parent, "a1", stop_after=4)
    assert code == PLANNED_STOP and len(first) == 4
    code, rest = leg(tmp_path / "stop", data, parent, "a2")
    assert code == DONE
    assert_same(control, tmp_path / "stop", [first, rest], data)
    stop = StopFlag()

    class Terminate(transformers.TrainerCallback):
        def on_substep_end(self, args, state, control, **kwargs):
            stop.requested = state.global_step == 2

    code, first = leg(tmp_path / "sig", data, parent, "a1", stop=stop, callbacks=[Terminate()])
    assert code == INTERRUPTED and len(first) == 3
    _, rest = leg(tmp_path / "sig", data, parent, "a2")
    assert_same(control, tmp_path / "sig", [first, rest], data)


def test_an_unfinished_batch_is_sampled_again_from_its_own_policy(control, data, parent, tmp_path):
    """Killed after generation, with half of the gradients accumulated."""

    class Kill(transformers.TrainerCallback):
        def on_substep_end(self, args, state, control, **kwargs):
            if state.global_step == 3:
                raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        leg(tmp_path, data, parent, "a1", callbacks=[Kill()])
    lost = lines(tmp_path / "a1" / "rollouts.jsonl")
    assert max(row["update"] for row in lost) == 4
    assert complete_steps(LocalStore(tmp_path / "store", "r"))[-1] == 3
    code, rest = leg(tmp_path, data, parent, "a2")
    assert code == DONE
    again = lines(tmp_path / "a2" / "rollouts.jsonl")
    assert [r for r in again if r["update"] == 4] == [r for r in lost if r["update"] == 4]
    first = read_trace(tmp_path / "a1" / "trace.jsonl")
    assert_same(control, tmp_path, [first[:3], rest], data)


def test_the_policy_learns_what_is_rewarded(data, parent, tmp_path):
    settings = config(
        total_updates=24,
        milestone_updates=[],
        completions=8,
        prompts_per_update=4,
        generation_batch=32,
        curriculum={"attempts": 8, "lowest": 1, "highest": 7, "screen": 12, "passes": 2},
        save_every=100,
        optimizer={"name": "adamw_torch", "learning_rate": 0.01},
    )
    with contextlib.suppress(NothingToPractiseError):  # when it solves every prompt
        leg(tmp_path, data, parent, "a1", settings)
    # Success on the practised prompts stays level by design, because solved ones are left out. Each
    # screening tries all prompts here, so it shows what the policy can do.
    screens = [r for r in lines(tmp_path / "a1" / "curriculum.jsonl") if "pool_success" in r]
    assert screens[0]["pool_success"] < 0.5 and screens[-1]["pool_success"] > 0.9, screens


@pytest.mark.parametrize("kind", ["equal rewards", "all cut off"])
def test_an_update_without_signal_leaves_the_weights_alone(data, parent, tmp_path, kind):
    """AdamW alone would still apply weight decay and old momentum."""
    states = []

    class Watch(transformers.TrainerCallback):
        def on_step_begin(self, args, state, control, model=None, **kwargs):
            states.append(adapter_state(model))

        def on_step_end(self, args, state, control, model=None, **kwargs):
            states.append(adapter_state(model))

    def scorer(row, text, truncated):
        if kind == "equal rewards" and len(states) >= 3:
            return scored(True)
        return first_letter(row, text, truncated)

    options = {"scorer": scorer, "callbacks": [Watch()]}
    changes = {"total_updates": 2, "milestone_updates": []}
    changes["optimizer"] = {"name": "adamw_torch", "learning_rate": 0.02, "weight_decay": 0.5}
    if kind == "all cut off":
        changes["completion_tokens"] = 1
        options["loader"] = loader(data.family, parent, ends=False)
    _, trace = leg(tmp_path, data, parent, "a1", config(**changes), **options)
    skipped = [row["skipped"] for row in trace]
    assert skipped == ([False, True] if kind == "equal rewards" else [True, True])
    for index, skip in enumerate(skipped):
        before, after = states[2 * index], states[2 * index + 1]
        same = all(torch.equal(before[name], after[name]) for name in before)
        assert same == skip


def test_nothing_to_practise_stops_with_the_distribution(data, parent, tmp_path):
    with pytest.raises(NothingToPractiseError, match="0 of 6 prompts are mixed"):
        leg(tmp_path, data, parent, "a1", scorer=lambda row, text, truncated: scored(False))
    (row,) = lines(tmp_path / "a1" / "curriculum.jsonl")
    assert row["successes"] == {"0": 6, "1": 0, "2": 0, "3": 0, "4": 0}


def test_both_ways_to_end_a_turn_count_as_finished(family):
    ends = grpo.end_tokens(family)
    names = [family.tokenizer.id_to_token(token) for token in ends]
    assert names == ["<turn|>", "<|tool_response>", "<eos>"]


def test_another_reward_does_not_resume(data, parent, tmp_path):
    leg(tmp_path, data, parent, "a1", stop_after=2)
    changed = config(reward={"version": "r2", "format": 0.1})
    with pytest.raises(IncompatibleRunError, match=r"reward\.spec\.format"):
        leg(tmp_path, data, parent, "a2", changed)


class StopWhileGenerating:
    """Asks for a stop during the given generation call, as a signal would."""

    def __init__(self, stop, monkeypatch, at):
        from trl import GRPOTrainer

        self.calls, original = 0, GRPOTrainer._generate_single_turn

        def counted(trainer, *args, **kwargs):
            self.calls += 1
            if self.calls == at:
                stop.requested = True
            return original(trainer, *args, **kwargs)

        monkeypatch.setattr(GRPOTrainer, "_generate_single_turn", counted)


def generation_calls(root, data, parent, monkeypatch):
    """How many generation calls each finished update needed, screenings included."""
    with monkeypatch.context() as patch:
        counter, after = StopWhileGenerating(StopFlag(), patch, at=None), []

        class Count(transformers.TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                after.append(counter.calls)

        leg(root, data, parent, "count", callbacks=[Count()])
    return after


def test_a_stop_during_a_screening_saves_the_last_update(
    control, data, parent, tmp_path, monkeypatch
):
    """A screening outlasts the time that a job gets for its last checkpoint."""
    after = generation_calls(tmp_path / "count", data, parent, monkeypatch)
    curriculum = lines(control[0] / "c1" / "curriculum.jsonl")
    later = next(row["update"] for row in curriculum if "screened" in row and row["update"] > 0)
    settings = config(save_every=100, milestone_updates=[])
    code, trace = leg(tmp_path / "whole", data, parent, "w", settings)
    assert code == DONE
    for name, update in (("start", 0), ("later", later)):
        root, stop = tmp_path / name, StopFlag()
        with monkeypatch.context() as patch:
            counter = StopWhileGenerating(stop, patch, at=(after[update - 1] if update else 0) + 1)
            code, first = leg(root, data, parent, "a1", settings, stop=stop)
        assert (code, len(first)) == (INTERRUPTED, update)
        assert counter.calls == (after[update - 1] if update else 0) + 1, "no further part is made"
        assert complete_steps(LocalStore(root / "store", "r")) == [update]
        code, rest = leg(root, data, parent, "a2", settings)
        assert code == DONE
        assert compare(trace, first + rest, first=1, last=6, tolerance=1e-6).passed

    # With a checkpoint of this very update, nothing has to be saved a second time.
    stop = StopFlag()
    with monkeypatch.context() as patch:
        StopWhileGenerating(stop, patch, at=after[later - 1] + 1)
        code, _ = leg(tmp_path / "saved", data, parent, "a1", stop=stop)
    assert code == INTERRUPTED
    assert complete_steps(LocalStore(tmp_path / "saved" / "store", "r"))[-1] == later
