# ruff: noqa: E402
"""05C: a toy Ministral trained by the real DPO trainer against the base model as reference."""

import json

import pytest

pytest.importorskip("trl", reason="needs the parity group")
pytestmark = pytest.mark.trainer

import torch
import transformers
from dpotoy import NAME, config, pair_set
from safetensors.torch import load_file, save_file
from temper_train import dpo
from temper_train.checkpoint import complete_steps, restore_latest
from temper_train.config import ConfigError
from temper_train.data import pairs
from temper_train.exits import DONE, INTERRUPTED, PLANNED_STOP
from temper_train.identity import IncompatibleRunError
from temper_train.models import attach
from temper_train.parents import (
    WEIGHTS,
    adapter_state,
    adapters_enabled,
    continued,
    copy_adapter,
    fetch_parent,
)
from temper_train.runs import TrainingHaltedError
from temper_train.scratch.dpo_loss import dpo_loss, sequence_log_probs
from temper_train.smoke import StopFlag
from temper_train.store import LocalStore
from temper_train.trace import compare, read_trace
from tinymodels import tiny
from trainkit import toy_families


@pytest.fixture(scope="module")
def family(tmp_path_factory):
    return toy_families(tmp_path_factory.mktemp("families"))[NAME]


@pytest.fixture(scope="module")
def data(family):
    return pair_set(family)


@pytest.fixture(scope="module")
def parent(tmp_path_factory, family):
    """A trained adapter: not zero, so the policy differs from the base before the first update."""
    directory = tmp_path_factory.mktemp("parent")
    model, _ = fresh(family)(config())
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".lora_B." in name:
                parameter.copy_(0.05 * torch.randn(parameter.shape, generator=generator))
    model.save_pretrained(directory)
    return directory


def fresh(family):
    def load(settings):
        return attach(tiny(NAME, family.tokenizer.get_vocab_size()), settings)

    return load


def leg(root, data, parent, attempt, settings=None, run="r", **options):
    code = dpo.run_dpo(
        settings or config(),
        data,
        LocalStore(root / "store", run),
        loader=options.pop("loader", None) or continued(parent, fresh(data.family)),
        attempt_id=attempt,
        output_dir=root / attempt,
        resume=options.pop("resume", True),
        **options,
    )
    path = root / attempt / "trace.jsonl"
    return code, read_trace(path) if path.exists() else []


def adapter(root, settings, data, run="r"):
    store = LocalStore(root / "store", run)
    identity = settings.identity(data.order_sha256, data.family.digests)
    restored = restore_latest(store, root / f"final-{run}", identity)
    return restored.step, load_file(restored.directory / WEIGHTS)


@pytest.fixture(scope="module")
def control(tmp_path_factory, data, parent):
    root = tmp_path_factory.mktemp("control")
    code, trace = leg(root, data, parent, "c1")
    assert code == DONE
    return root, trace


def full_scores(model, batch, enabled):
    """Sums computed from plain logits, without any TRL code."""
    labels = batch["input_ids"].masked_fill(batch["completion_mask"] == 0, -100)

    def scores():
        inputs = {k: batch[k] for k in ("input_ids", "attention_mask")}
        return sequence_log_probs(model(**inputs).logits, labels)

    if enabled:
        return scores()
    with torch.no_grad(), model.disable_adapter():
        return scores()


def batch_of(data, chosen):
    pad = data.family.token_id(data.family.spec.pad)
    return dpo.collate_pairs([dpo._row(data.examples[i], i) for i in chosen], pad)


def test_the_plan_example_of_a_margin():
    score = [torch.tensor([value]) for value in (-6.0, -10.0, -8.0, -9.0)]
    result = dpo_loss(*score, beta=0.1)
    assert float(result.margin) == pytest.approx(0.3)
    policy = dpo.Pass(True, True, torch.tensor([-6.0, -10.0]), [2, 5])
    reference = dpo.Pass(False, False, torch.tensor([-8.0, -9.0]), [2, 5])
    (record,) = dpo.pair_scores(["p"], policy, reference, 0.1)
    assert record["margin"] == pytest.approx(0.3)
    assert (record["chosen_per_token"], record["rejected_per_token"]) == (-3.0, -2.0)


def test_the_first_update_equals_the_scratch_loss_on_the_undivided_batch(control, data, parent):
    """Loss and gradients against M3, with the base model as reference and one pair at a time."""
    root, trace = control
    model, _ = continued(parent, fresh(data.family))(config())
    batch = batch_of(data, range(4))
    policy, reference = full_scores(model, batch, True), full_scores(model, batch, False)
    result = dpo_loss(*policy.chunk(2), *reference.chunk(2), beta=0.1)
    assert trace[0]["loss"] == pytest.approx(float(result.loss), abs=1e-5)
    assert trace[0]["margin"] == pytest.approx(float(result.margin.mean()), abs=1e-5)
    assert abs(trace[0]["margin"]) > 1e-4, "against a copy of the adapter this would be zero"
    result.loss.backward()
    norm = torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]).norm()
    assert trace[0]["grad_norm"] == pytest.approx(float(norm), rel=1e-4)
    records = read_trace(root / "c1" / "pairs.jsonl")[:4]
    for i, record in enumerate(records):
        assert record["pair_id"] == data.ids[i]
        assert record["policy_chosen"] == pytest.approx(float(policy[i]), abs=1e-4)
        assert record["reference_rejected"] == pytest.approx(float(reference[4 + i]), abs=1e-4)
        assert record["chosen_tokens"] == data.examples[i].chosen.supervised


def test_the_schedule_covers_every_pair_once_with_a_short_last_update(control, data):
    root, trace = control
    settings = config()
    assert settings.updates == 3 and settings.milestones == {2: "midpoint", 3: "final"}
    assert [name for row in trace for name in row["input_ids"]] == data.ids
    assert [len(row["input_ids"]) for row in trace] == [4, 4, 2]
    assert trace[-1]["rows"] == 10
    store = LocalStore(root / "store", "r")
    for name, step in (("midpoint", 2), ("final", 3)):
        pin = json.loads(store.read_bytes(f"selected/{name}/manifest.json"))
        assert pin["global_step"] == step


def trainer_of(data, parent, tmp_path, settings=None, loader=None):
    from temper_train.runs import Run

    settings = settings or config()
    model, _ = (loader or continued(parent, fresh(data.family)))(settings)
    run = Run(settings, data.order_sha256, tmp_path, transformers.TrainerCallback(), StopFlag())
    return model, dpo.make_trainer(model, settings, data, run, "fp32")


def test_wrapping_keeps_one_adapter_with_the_parent_weights(data, parent, tmp_path):
    _, trainer = trainer_of(data, parent, tmp_path)
    assert list(trainer.model.peft_config) == ["default"]
    assert not any(".ref." in name for name, _ in trainer.model.named_parameters())
    stored = load_file(parent / WEIGHTS)
    now = {k.replace(".default.", "."): v for k, v in adapter_state(trainer.model).items()}
    assert now.keys() == stored.keys()
    assert all(torch.equal(now[name], stored[name]) for name in stored)


def test_the_reference_repeats_and_does_not_move(control, data, parent, tmp_path):
    root, _ = control
    _, trainer = trainer_of(data, parent, tmp_path)
    batch = batch_of(data, range(3))
    first = dpo.score_pairs(trainer.model, trainer.watch, batch)
    second = dpo.score_pairs(trainer.model, trainer.watch, batch)
    assert torch.equal(first[1].sums, second[1].sums)
    base = tiny(NAME, data.family.tokenizer.get_vocab_size())
    labels = batch["input_ids"].masked_fill(batch["completion_mask"] == 0, -100)
    with torch.no_grad():
        inputs = {k: batch[k] for k in ("input_ids", "attention_mask")}
        bare = sequence_log_probs(base(**inputs).logits, labels)
    assert first[1].sums.tolist() == pytest.approx(bare.tolist(), abs=1e-4)
    # The panel compares the reference after every update of the control run and stops if it moves.
    panel = read_trace_rows(root / "c1" / "panel.jsonl")
    assert [row["step"] for row in panel] == [0, 1, 2, 3]
    assert panel[-1]["margin"] > panel[0]["margin"]


def read_trace_rows(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def test_small_reference_drift_is_not_a_moved_base():
    left = [(-12.0, -13.0)]
    right = [(-12.00001, -13.00001)]
    assert dpo._same_reference(left, right)
    assert not dpo._same_reference(left, [(-11.0, -13.0)])


def test_a_moving_reference_stops_the_run(data, parent, tmp_path):
    class Nudge(transformers.TrainerCallback):
        def on_optimizer_step(self, args, state, control, model=None, **kwargs):
            with torch.no_grad():
                model.get_output_embeddings().weight.add_(0.01)

    # Before the panel looks again at the end of this update.
    with pytest.raises(TrainingHaltedError, match="reference changed"):
        leg(tmp_path, data, parent, "a1", callbacks=[Nudge()])
    assert complete_steps(LocalStore(tmp_path / "store", "r")) == []


def test_the_adapter_comes_back_after_a_failed_reference_pass(data, parent, tmp_path):
    _, trainer = trainer_of(data, parent, tmp_path)
    model = trainer.model
    state = adapter_state(model)

    def fail(module, args, kwargs):
        if not adapters_enabled(module):
            raise RuntimeError("out of memory")

    hook = model.register_forward_pre_hook(fail, with_kwargs=True)
    with pytest.raises(RuntimeError, match="out of memory"):
        dpo.score_pairs(model, trainer.watch, batch_of(data, [0]))
    inputs = batch_of(data, [0])
    with pytest.raises(RuntimeError, match="out of memory"):
        trainer.compute_loss(model, inputs)
    hook.remove()
    assert adapters_enabled(model) and model.training
    assert all(torch.equal(value, state[name]) for name, value in adapter_state(model).items())


def test_a_policy_pass_without_the_adapter_is_noticed(data, parent, tmp_path):
    _, trainer = trainer_of(data, parent, tmp_path)
    trainer.model.base_model.disable_adapter_layers()
    with pytest.raises(TrainingHaltedError, match="expected policy, then reference"):
        trainer.compute_loss(trainer.model, batch_of(data, [0]))


def test_one_update_moves_the_margin_and_swapping_reverses_it(data, parent, tmp_path):
    chosen = [i for i, reason in enumerate(data.reasons) if reason == "success_vs_fail"][:4]
    settings = config(
        data={"path": "p", "rows": 4},
        optimizer={"name": "adamw_torch", "learning_rate": 0.005},
        warmup_share=0,
        diagnostic={"pairs": 4, "every": 1},
    )
    change = {}
    for label in ("as given", "swapped"):
        examples = [data.examples[i] for i in chosen]
        if label == "swapped":
            examples = [pairs.PairExample(e.rejected, e.chosen, e.prompt) for e in examples]
        ids = [data.ids[i] for i in chosen]
        part = dpo.prepare_pairs(settings, ids, examples, ["success_vs_fail"] * 4, data.family)
        leg(tmp_path / label, part, parent, "a1", settings)
        before, after = read_trace_rows(tmp_path / label / "a1" / "panel.jsonl")
        assert after["margin"] > before["margin"], label
        change[label] = (before["margin"], after["margin"] - before["margin"])
    assert change["swapped"][0] == pytest.approx(-change["as given"][0], abs=1e-6)


def test_a_mixed_objective_adds_the_chosen_likelihood(data, parent, tmp_path):
    settings = config(loss_types=["sigmoid", "sft"], loss_weights=[1.0, 0.2])
    _, trace = leg(tmp_path, data, parent, "a1", settings, stop_after=2)
    records = read_trace(tmp_path / "a1" / "pairs.jsonl")[:4]
    preference = sum(
        -torch.nn.functional.logsigmoid(torch.tensor(r["margin"])).item() for r in records
    )
    likelihood = sum(-r["chosen_per_token"] for r in records)
    assert trace[0]["loss"] == pytest.approx(preference / 4 + 0.2 * likelihood / 4, abs=1e-4)


def assert_same(control, root, legs, data):
    first, trace = control
    joined = [row for rows in legs for row in rows]
    result = compare(trace, joined, first=1, last=len(trace), tolerance=1e-6)
    assert result.passed, result.as_dict()
    left, right = adapter(first, config(), data), adapter(root, config(), data)
    assert left[0] == right[0] == 3
    assert max(float((left[1][k] - right[1][k]).abs().max()) for k in left[1]) <= 1e-6


def test_a_stop_a_kill_and_a_signal_all_continue_exactly(control, data, parent, tmp_path):
    code, first = leg(tmp_path / "stop", data, parent, "a1", stop_after=2)
    assert code == PLANNED_STOP
    code, rest = leg(tmp_path / "stop", data, parent, "a2")
    assert code == DONE
    assert_same(control, tmp_path / "stop", [first, rest], data)
    # The panel history came along with the checkpoint. The resume did not repeat its last score.
    state = LocalStore(tmp_path / "stop" / "store", "r")
    saved = json.loads(state.read_bytes("checkpoints/step-000003/trainer_state.json"))
    assert [e["step"] for e in saved["log_history"] if "panel" in e] == [0, 1, 2, 3]

    class Kill(transformers.TrainerCallback):
        def on_substep_end(self, args, state, control, **kwargs):
            if state.global_step == 2:
                raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        leg(tmp_path / "kill", data, parent, "a1", callbacks=[Kill()])
    code, rest = leg(tmp_path / "kill", data, parent, "a2")
    lost = read_trace(tmp_path / "kill" / "a1" / "trace.jsonl")
    assert_same(control, tmp_path / "kill", [lost[:2], rest], data)

    stop = StopFlag()

    class Terminate(transformers.TrainerCallback):
        def on_substep_end(self, args, state, control, **kwargs):
            stop.requested = True

    code, first = leg(tmp_path / "sig", data, parent, "a1", stop=stop, callbacks=[Terminate()])
    assert code == INTERRUPTED and [row["update"] for row in first] == [1]
    _, rest = leg(tmp_path / "sig", data, parent, "a2")
    assert_same(control, tmp_path / "sig", [first, rest], data)


def test_only_three_falls_of_both_likelihoods_raise_the_alarm():
    def history(chosen, rejected):
        return [
            {"chosen_per_token": c, "rejected_per_token": r}
            for c, r in zip(chosen, rejected, strict=True)
        ]

    down, flat = [-1, -2, -3, -4], [-1, -2, -3, -3]
    assert dpo.displaced(history(down, down))
    assert not dpo.displaced(history(down, flat))
    assert not dpo.displaced(history([-1, -2, -1, -4], down))
    assert not dpo.displaced(history(down[:3], down[:3])), "two falls are not enough"
    assert dpo.displaced(history([0, -9, -9, *down][2:], [0, 0, 0, *down][2:]))


def test_the_panel_is_balanced_and_fixed(data):
    rows = dpo.panel_rows(data, 4, 3407)
    reasons = [data.reasons[i] for i in rows]
    assert reasons.count("fewer_steps") == reasons.count("success_vs_fail") == 2
    assert rows == dpo.panel_rows(data, 4, 3407)
    assert len(dpo.panel_rows(data, 99, 1)) == len(data.ids)


def test_a_branch_keeps_the_optimizer_and_changes_only_the_objective(data, parent, tmp_path):
    leg(tmp_path, data, parent, "a1", stop_after=2, run="origin")
    origin = LocalStore(tmp_path / "store", "origin")
    pin = json.loads(origin.read_bytes("selected/midpoint/manifest.json"))
    branch = {
        "run": "origin",
        "step": 2,
        "revision": pin["revision"].ljust(40, "0")[:40],
        "reason": "both likelihoods fell on the panel",
    }
    mixed = {"loss_types": ["sigmoid", "sft"], "loss_weights": [1.0, 0.2], "branch": branch}

    class Exact:
        """Local revisions are shorter than the Hub's 40 characters."""

        def __init__(self, run):
            self.store = LocalStore(tmp_path / "store", run)

        def __getattr__(self, name):
            method = getattr(self.store, name)
            return lambda path, *rest: (
                method(path, *rest[:-1], pin["revision"]) if rest else method(path)
            )

    options = {"branch_store": Exact, "run": "mixed"}
    code, trace = leg(tmp_path, data, parent, "b1", config(**mixed), **options)
    assert code == DONE and [row["update"] for row in trace] == [3]
    state = json.loads(
        LocalStore(tmp_path / "store", "mixed").read_bytes(
            "checkpoints/step-000003/trainer_state.json"
        )
    )
    steps = [e["step"] for e in state["log_history"] if "panel" in e]
    assert steps == [0, 1, 2, 2, 3], "the same panel is scored before the first new update"
    with pytest.raises(ConfigError, match="may only change"):
        changed = {"optimizer": {"name": "adamw_torch", "learning_rate": 0.02}}
        leg(tmp_path, data, parent, "b2", config(**mixed, **changed), **{**options, "run": "x"})
    with pytest.raises(ConfigError, match="changes nothing"):
        leg(tmp_path, data, parent, "b3", config(branch=branch), **{**options, "run": "y"})


def test_the_parent_is_pinned_down_to_its_bytes(data, parent, tmp_path):
    from temper_train.checkpoint import CheckpointWriter, Position

    store = LocalStore(tmp_path, "toy-sft")
    writer = CheckpointWriter(store, attempt_id="a", identity={"stage": "sft"})
    (parent / "rng_state.pth").write_bytes(b"x")
    revision = writer.save(parent, Position(7, 0, 0), ["rng_state.pth"])
    manifest = json.loads(store.read_bytes("checkpoints/step-000007/manifest.json"))
    digest = manifest["files"][WEIGHTS]["sha256"]
    pin = config().parent.model_copy(
        update={"step": 7, "revision": revision, "adapter_sha256": digest}
    )
    directory = fetch_parent(pin, store, tmp_path / "parent")
    assert load_file(directory / WEIGHTS).keys() == load_file(parent / WEIGHTS).keys()
    with pytest.raises(ConfigError, match="not cccc"):
        fetch_parent(pin.model_copy(update={"adapter_sha256": "c" * 64}), store, tmp_path / "p2")
    with pytest.raises(ConfigError, match="M4 has to select one"):
        fetch_parent(pin.model_copy(update={"step": None}), store, tmp_path / "p3")


def test_an_incomplete_or_untrained_parent_is_refused(data, parent, tmp_path):
    model, _ = fresh(data.family)(config())
    stored = load_file(parent / WEIGHTS)
    name = next(iter(stored))
    save_file({k: v for k, v in stored.items() if k != name}, tmp_path / "short.safetensors")
    with pytest.raises(ConfigError, match="1 adapter tensors do not match"):
        copy_adapter(model, tmp_path / "short.safetensors")
    zero = {k: v * 0 if ".lora_B." in k else v for k, v in stored.items()}
    save_file(zero, tmp_path / "zero.safetensors")
    with pytest.raises(ConfigError, match="never trained"):
        copy_adapter(model, tmp_path / "zero.safetensors")
    settings = config(adapter={"rank": 3, "alpha": 4})
    with pytest.raises(ConfigError, match="rank and alpha"):
        continued(parent, fresh(data.family))(settings)


def test_a_changed_objective_does_not_resume(data, parent, tmp_path):
    leg(tmp_path, data, parent, "a1", stop_after=2)
    with pytest.raises(IncompatibleRunError, match="beta"):
        leg(tmp_path, data, parent, "a2", config(beta=0.05))


def test_a_broken_loss_is_never_saved(data, parent, tmp_path):
    def broken(settings):
        model, matches = continued(parent, fresh(data.family))(settings)

        def poison(module, inputs, output):
            return output * float("nan")

        model.get_input_embeddings().register_forward_hook(poison)
        return model, matches

    with pytest.raises((TrainingHaltedError, ValueError)):
        leg(tmp_path, data, parent, "a1", loader=broken)
    assert complete_steps(LocalStore(tmp_path / "store", "r")) == []


def test_repeated_pairs_do_not_fill_the_panel(data):
    """The qualification repeats a few pairs, and all copies of one sort next to each other."""
    count, copies = len(data.ids), 8
    repeated = dpo.PairSet(
        data.ids * copies, "x", data.examples * copies, data.reasons * copies, data.family
    )
    rows = dpo.panel_rows(repeated, count, 3407)
    assert sorted(repeated.ids[row] for row in rows) == sorted(data.ids)
    assert rows == dpo.panel_rows(data, count, 3407)


def test_a_resume_does_not_interrupt_a_series_of_declines(data, parent, tmp_path, monkeypatch):
    """Each measurement is worse than the one before, except that a resume repeats the last."""
    histories = []

    class Falling(dpo.Panel):
        def _record(self, state, control):
            self.step = state.global_step
            super()._record(state, control)
            scores = [entry[dpo.PANEL] for entry in state.log_history if dpo.PANEL in entry]
            histories.append([score["chosen_per_token"] for score in scores])

        def measure(self):
            return dict.fromkeys(("chosen_per_token", "rejected_per_token"), -1.0 - self.step)

    monkeypatch.setattr(dpo, "Panel", Falling)
    leg(tmp_path, data, parent, "a1", stop_after=2)
    leg(tmp_path, data, parent, "a2")
    assert histories[2] == histories[3] == [-1.0, -2.0, -3.0], "the resume adds nothing"
    assert histories[-1] == [-1.0, -2.0, -3.0, -4.0]
    alarms = [row["displaced"] for row in read_trace_rows(tmp_path / "a2" / "panel.jsonl")]
    assert alarms == [False, True]
