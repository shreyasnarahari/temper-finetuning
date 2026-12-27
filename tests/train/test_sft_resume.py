# ruff: noqa: E402
"""A toy E4B trained by the real trainer, interrupted in every way that Plan 04 expects."""

import json

import pytest

pytest.importorskip("trl", reason="needs the parity group")
pytestmark = pytest.mark.trainer

import torch
import transformers
from safetensors.torch import load_file
from temper_sandbox.core.records import Message
from temper_train.checkpoint import complete_steps, restore_latest
from temper_train.config import ConfigError, SftConfig
from temper_train.exits import DONE, INTERRUPTED, PLANNED_STOP
from temper_train.identity import IncompatibleRunError
from temper_train.models import attach
from temper_train.sft import TrainingHaltedError, consumption, prepare, run_sft
from temper_train.smoke import StopFlag
from temper_train.store import LocalStore
from temper_train.trace import compare, read_trace
from tinymodels import tiny
from trainkit import toy_families

ROWS = 10


def conversation(number):
    """Unequal lengths, so that averaging microbatches instead of tokens would show."""
    text = "ok " * (1 + number % 4)
    return [Message(role="user", content=f"q{number}"), Message(role="assistant", content=text)], []


def config(**changes):
    values = {
        "run": "toy",
        "family": "gemma-4-e4b",
        "loader": "transformers",
        "base": {"repository": "toy/e4b", "revision": "a" * 40, "storage": "bf16"},
        "data": {"mixture": "m", "parent": "p", "subset": "all", "rows": ROWS},
        "adapter": {"rank": 2, "alpha": 4},
        "optimizer": {"name": "adamw_torch", "learning_rate": 0.02},
        "context": 512,
        "micro_batch": 2,
        "accumulation": 2,
        "epochs": 2,
        "warmup_share": 0.3,
        "milestone_rows": [4, 8],
    }
    return SftConfig.model_validate({**values, **changes})


@pytest.fixture(scope="module")
def family(tmp_path_factory):
    return toy_families(tmp_path_factory.mktemp("families"))["gemma-4-e4b"]


@pytest.fixture(scope="module")
def data(family):
    ids = [f"row-{number}" for number in range(ROWS)]
    return prepare(config(), ids, [conversation(number) for number in range(ROWS)], family)


def loader(family):
    def load(settings):
        model = tiny("gemma-4-e4b", family.tokenizer.get_vocab_size())
        return attach(model, settings)

    return load


def leg(root, data, attempt, run="r", settings=None, **options):
    code = run_sft(
        settings or config(),
        data,
        LocalStore(root / "store", run),
        attempt_id=attempt,
        output_dir=root / attempt,
        resume=options.pop("resume", True),
        loader=options.pop("loader", loader(data.family)),
        **options,
    )
    path = root / attempt / "trace.jsonl"
    return code, read_trace(path) if path.exists() else []


def adapter(root, run="r"):
    store = LocalStore(root / "store", run)
    identity = json.loads((root / "identity.json").read_text("utf-8"))
    restored = restore_latest(store, root / f"final-{run}", identity)
    return restored.step, load_file(restored.directory / "adapter_model.safetensors")


@pytest.fixture(scope="module")
def control(tmp_path_factory, data):
    root = tmp_path_factory.mktemp("control")
    code, rows = leg(root, data, "c1")
    assert code == DONE
    identity = config().identity(data.order_sha256, data.family.digests)
    (root / "identity.json").write_text(json.dumps(identity), "utf-8")
    return rows, adapter(root), identity


def assert_same_run(control, root, legs):
    rows, (step, weights), identity = control
    joined = [row for leg_rows in legs for row in leg_rows]
    result = compare(rows, joined, first=1, last=len(rows), tolerance=1e-6)
    assert result.passed, result.as_dict()
    counts = [row["supervised_tokens"] for row in rows]
    assert [row["supervised_tokens"] for row in joined] == counts
    (root / "identity.json").write_text(json.dumps(identity), "utf-8")
    final, actual = adapter(root)
    assert final == step
    assert weights.keys() == actual.keys()
    assert max(float((weights[k] - actual[k]).abs().max()) for k in weights) <= 1e-6


def test_the_control_follows_the_mixture_and_its_schedule(control, data):
    rows, (step, _), _ = control
    order = [data.ids[i] for i in consumption(ROWS, 2, 3407)]
    assert order[:ROWS] == data.ids, "the first epoch is the mixture's own order"
    assert sorted(order[ROWS:]) == sorted(data.ids) and order[ROWS:] != data.ids
    assert [name for row in rows for name in row["input_ids"]] == order
    assert step == config().updates == 5
    assert rows[0]["lr"] == 0.0 or rows[0]["lr"] < rows[1]["lr"]
    assert rows[-1]["loss"] < rows[0]["loss"]


def test_a_planned_stop_after_one_update_continues_exactly(control, data, tmp_path):
    code, first = leg(tmp_path, data, "a1", stop_after=1)
    assert code == PLANNED_STOP
    assert [row["update"] for row in first] == [1]
    # The same request again has nothing to do and must not load a model.
    assert leg(tmp_path, data, "a2", stop_after=1, loader=None) == (PLANNED_STOP, [])
    code, rest = leg(tmp_path, data, "a3")
    assert code == DONE
    assert_same_run(control, tmp_path, [first, rest])
    assert leg(tmp_path, data, "a4", loader=None) == (DONE, [])


def test_a_kill_in_mid_accumulation_resumes_from_the_last_complete_step(control, data, tmp_path):
    class Kill(transformers.TrainerCallback):
        def on_substep_end(self, args, state, control, **kwargs):
            if state.global_step == 3:
                raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        leg(tmp_path, data, "a1", callbacks=[Kill()])
    store = LocalStore(tmp_path / "store", "r")
    assert complete_steps(store) == [1, 2]
    code, rest = leg(tmp_path, data, "a2")
    assert code == DONE
    lost = read_trace(tmp_path / "a1" / "trace.jsonl")
    assert [row["update"] for row in lost] == [1, 2, 3]
    assert_same_run(control, tmp_path, [lost[:2], rest])


def test_a_signal_saves_at_the_next_complete_update(control, data, tmp_path):
    stop = StopFlag()

    class Terminate(transformers.TrainerCallback):
        def on_substep_end(self, args, state, control, **kwargs):
            if state.global_step == 2:
                stop.requested = True

    code, first = leg(tmp_path, data, "a1", stop=stop, callbacks=[Terminate()])
    assert code == INTERRUPTED
    assert [row["update"] for row in first] == [1, 2, 3]
    code, rest = leg(tmp_path, data, "a2")
    assert code == DONE
    assert_same_run(control, tmp_path, [first, rest])


def test_a_planned_stop_must_be_a_milestone(data, tmp_path):
    with pytest.raises(ConfigError, match="one of the milestones"):
        leg(tmp_path, data, "a1", stop_after=3, loader=None)


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"optimizer": {"name": "adamw_torch", "learning_rate": 0.01}}, "learning_rate"),
        ({"warmup_share": 0.5}, "warmup_updates"),
        ({"micro_batch": 1, "accumulation": 4}, "micro_batch"),
        ("template", "tokenizer.template"),
        ("order", "order_sha256"),
    ],
)
def test_a_changed_run_refuses_the_checkpoint(data, tmp_path, change, field):
    leg(tmp_path, data, "a1", stop_after=1)
    settings = config(**change) if isinstance(change, dict) else config()
    changed = data
    if change == "template":
        spec = data.family.spec.model_copy(update={"options": {"enable_thinking": True}})
        family = type(data.family)(spec, data.family.directory)
        changed = type(data)(data.ids, data.order_sha256, data.examples, family)
    elif change == "order":
        ids = data.ids[::-1]
        changed = prepare(settings, ids, [conversation(9 - n) for n in range(ROWS)], data.family)
    with pytest.raises(IncompatibleRunError) as caught:
        leg(tmp_path, changed, "a2", settings=settings, loader=None)
    assert any(field in name for name in caught.value.differences)


def test_a_broken_loss_stops_before_it_is_saved(data, tmp_path):
    def broken(settings):
        model, matches = loader(data.family)(settings)

        def poison(module, inputs, output):
            return output * float("nan") if seen.append(1) or len(seen) > 4 else output

        seen = []
        model.get_input_embeddings().register_forward_hook(poison)
        return model, matches

    with pytest.raises(TrainingHaltedError, match="loss nan"):
        leg(tmp_path, data, "a1", loader=broken)
    assert complete_steps(LocalStore(tmp_path / "store", "r")) == [1, 2]
    assert len(read_trace(tmp_path / "a1" / "trace.jsonl")) == 3


def test_milestones_survive_the_rolling_retention(control, data, tmp_path):
    leg(tmp_path, data, "a1")
    store = LocalStore(tmp_path / "store", "r")
    assert complete_steps(store) == [2, 5], "only two steps stay on the branch"
    for rows, step in ((4, 1), (8, 2), (20, 5)):
        pin = json.loads(store.read_bytes(f"selected/rows-{rows:06d}/manifest.json"))
        assert pin["global_step"] == step
        saved = f"checkpoints/step-{step:06d}/adapter_model.safetensors"
        assert saved in store.list_files(f"checkpoints/step-{step:06d}/", pin["revision"])


def test_an_unpinned_milestone_is_pinned_on_resume(data, tmp_path, monkeypatch):
    from temper_train.checkpoint import CheckpointWriter

    def killed(self, *args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(CheckpointWriter, "select", killed)
        with pytest.raises(KeyboardInterrupt):
            leg(tmp_path, data, "a1")
    leg(tmp_path, data, "a2", stop_after=1, loader=None)
    store = LocalStore(tmp_path / "store", "r")
    assert store.list_files("selected/rows-000004/")


def test_the_adapter_inventory_refuses_anything_else(data, tmp_path):
    def unfrozen(settings):
        model, matches = loader(data.family)(settings)
        next(p for n, p in model.named_parameters() if "vision_tower" in n).requires_grad_(True)
        return model, matches

    with pytest.raises(ConfigError, match="should be frozen"):
        leg(tmp_path, data, "a1", loader=unfrozen)

    def incomplete(settings):
        model, matches = loader(data.family)(settings)
        next(p for n, p in model.named_parameters() if "lora_B" in n).requires_grad_(False)
        return model, matches

    with pytest.raises(ConfigError, match="missing or misshaped"):
        leg(tmp_path, data, "a2", loader=incomplete)


def test_rows_that_do_not_fit_are_never_cut(family):
    with pytest.raises(ConfigError, match="over 20"):
        prepare(config(context=20), ["row-3"], [conversation(3)], family)


def test_every_supervised_token_weighs_the_same(control, data):
    """The loss of an update, recomputed from the masks alone.

    Gemma 4 tells transformers not to count tokens. The trainer then averages microbatches, which
    gives another value here because the rows have different lengths.
    """
    from temper_train.data.collate import collate
    from temper_train.scratch.dpo_loss import token_log_probs

    model, _ = loader(data.family)(config())
    batch = collate([vars(data.examples[i]) for i in range(4)], pad=0)
    with torch.no_grad():
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    values, scored = token_log_probs(logits, batch["labels"])
    expected = float(-values.sum() / scored.sum())
    halves = [-values[i : i + 2].sum() / scored[i : i + 2].sum() for i in (0, 2)]
    assert abs(float(sum(halves)) / 2 - expected) > 1e-3
    assert control[0][0]["loss"] == pytest.approx(expected, abs=1e-5)
    assert control[0][0]["supervised_tokens"] == int(scored.sum())
