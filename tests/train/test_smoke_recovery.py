"""The smoke trainer continues exactly, including after a kill in mid-accumulation."""

import json
import subprocess
import sys

import pytest

pytest.importorskip("torch")

import torch
from temper_train.checkpoint import NoRecoveryPointError, complete_steps, restore_latest
from temper_train.exits import DONE, INTERRUPTED, PLANNED_STOP
from temper_train.identity import IncompatibleRunError
from temper_train.smoke import SmokeConfig, SmokeTrainer, StopFlag, run_smoke
from temper_train.store import LocalStore
from temper_train.trace import compare, read_trace

CONFIG = SmokeConfig()


def leg(root, run_id, attempt, **options):
    code = run_smoke(
        options.pop("config", CONFIG),
        LocalStore(root / "store", run_id),
        attempt_id=attempt,
        output_dir=root / attempt,
        resume=True,
        **options,
    )
    return code, read_trace(root / attempt / "trace.jsonl")


@pytest.fixture(scope="module")
def control(tmp_path_factory):
    code, rows = leg(tmp_path_factory.mktemp("control"), "control", "c1")
    assert code == DONE
    assert [row["update"] for row in rows] == list(range(1, 51))
    return rows


def assert_exact(control, rows, first, last=50):
    result = compare(control, rows, first=first, last=last)
    assert result.passed
    assert result.max_error == 0.0


def test_loss_falls(control):
    losses = [row["loss"] for row in control]
    assert sum(losses[-10:]) < 0.7 * sum(losses[:10])


def test_planned_stop_then_resume_matches_the_control(control, tmp_path):
    code, before = leg(tmp_path, "r", "a1", stop_after_checkpoint=30)
    assert code == PLANNED_STOP
    assert_exact(control, before, 1, 30)
    code, after = leg(tmp_path, "r", "a2")
    assert code == DONE
    assert_exact(control, after, 31)
    # Resuming a finished run does nothing.
    assert leg(tmp_path, "r", "a3") == (DONE, [])


def test_kill_in_mid_accumulation_replays_uncommitted_microbatches(control, tmp_path):
    class Killed(Exception):
        pass

    def kill(update, microbatch):
        if (update, microbatch) == (37, 0):
            raise Killed

    with pytest.raises(Killed):
        leg(tmp_path, "r", "a1", on_microbatch=kill)
    code, after = leg(tmp_path, "r", "a2")
    assert code == DONE
    assert_exact(control, after, 31)


def test_termination_saves_at_the_optimizer_boundary(control, tmp_path):
    stop = StopFlag()

    def terminate(update, microbatch):
        if (update, microbatch) == (17, 0):
            stop.requested = True

    code, before = leg(tmp_path, "r", "a1", stop=stop, on_microbatch=terminate)
    assert code == INTERRUPTED
    assert [row["update"] for row in before] == list(range(1, 18))
    assert complete_steps(LocalStore(tmp_path / "store", "r")) == [17]
    code, after = leg(tmp_path, "r", "a2")
    assert code == DONE
    assert_exact(control, after, 18)


def test_kill_before_the_first_checkpoint_refuses_to_restart(tmp_path):
    def kill(update, microbatch):
        if update == 5:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        leg(tmp_path, "r", "a1", on_microbatch=kill)
    with pytest.raises(NoRecoveryPointError):
        leg(tmp_path, "r", "a2")
    assert not (tmp_path / "a2" / "trace.jsonl").exists()


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"learning_rate": 0.01}, "config.learning_rate"),
        ({"seed": 1}, "data.sha256"),
        ({"accumulation": 4}, "effective_batch"),
    ],
)
def test_changed_settings_stop_before_any_update(tmp_path, change, field):
    leg(tmp_path, "r", "a1", stop_after_checkpoint=30)
    changed = CONFIG.model_copy(update=change)
    with pytest.raises(IncompatibleRunError) as caught:
        leg(tmp_path, "r", "a2", config=changed)
    assert field in caught.value.differences


def test_a_run_with_checkpoints_requires_resume(tmp_path):
    leg(tmp_path, "r", "a1", stop_after_checkpoint=30)
    with pytest.raises(RuntimeError, match="pass --resume"):
        run_smoke(
            CONFIG,
            LocalStore(tmp_path / "store", "r"),
            attempt_id="a2",
            output_dir=tmp_path / "a2",
            resume=False,
        )


FRESH_PROCESS = """
import json, sys
from pathlib import Path
import torch
from temper_train.checkpoint import restore_latest
from temper_train.smoke import SmokeConfig, SmokeTrainer
from temper_train.store import LocalStore

root = Path(sys.argv[1])
trainer = SmokeTrainer(SmokeConfig())
restored = restore_latest(LocalStore(root / "store", "r"), root / "fresh", trainer.identity)
trainer.load(restored.directory)
print(json.dumps({
    "ids": [trainer.fixture.row_ids[i] for i in trainer.sampler.take(trainer.consumed, 5)],
    "random": torch.rand(4).tolist(),
    "optimizer_steps": [int(s["step"]) for s in trainer.optimizer.state.values()],
    "scheduler": trainer.scheduler.last_epoch,
    "lr": trainer.optimizer.param_groups[0]["lr"],
    "offset": restored.manifest["next_input_offset"],
}))
"""


def test_a_fresh_process_sees_the_same_next_inputs_and_randomness(tmp_path):
    leg(tmp_path, "r", "a1", stop_after_checkpoint=30)
    command = [sys.executable, "-c", FRESH_PROCESS, str(tmp_path)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    fresh = json.loads(result.stdout)

    reference = SmokeTrainer(CONFIG)
    for _ in range(30):
        reference.update()
    ids = [reference.fixture.row_ids[i] for i in reference.sampler.take(reference.consumed, 5)]
    assert fresh["ids"] == ids
    assert fresh["random"] == torch.rand(4).tolist()
    assert fresh["optimizer_steps"] == [30, 30]
    assert fresh["scheduler"] == 30
    assert fresh["lr"] == reference.optimizer.param_groups[0]["lr"]
    assert fresh["offset"] == 30 * CONFIG.rows_per_update % CONFIG.rows


@pytest.mark.parametrize("forgotten", ["rng", "optimizer", "scheduler", "sampler"])
def test_the_fixture_detects_each_kind_of_incomplete_restore(control, tmp_path, forgotten):
    """A comparison that cannot fail proves nothing, so drop one piece of state at a time."""
    leg(tmp_path, "r", "a1", stop_after_checkpoint=30)
    trainer = SmokeTrainer(CONFIG)
    store = LocalStore(tmp_path / "store", "r")
    trainer.load(restore_latest(store, tmp_path / "x", trainer.identity).directory)
    if forgotten == "rng":
        torch.manual_seed(0)
    elif forgotten == "optimizer":
        trainer.optimizer.state.clear()
    elif forgotten == "scheduler":
        trainer.scheduler.last_epoch = 0
    else:
        trainer.consumed = 0
    rows = [trainer.update() for _ in range(20)]
    assert not compare(control, rows, first=31, last=50).passed
