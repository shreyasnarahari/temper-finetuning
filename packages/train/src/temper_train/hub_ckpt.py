"""Hub checkpoints for Hugging Face trainers."""

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .checkpoint import CheckpointWriter, Position, Restored, restore_latest
from .store import CheckpointStore, HubStore, LocalStore

try:
    from transformers import TrainerCallback
except ImportError:  # the CPU suite exercises the callback without transformers
    TrainerCallback = object  # type: ignore[assignment,misc]

EARLY_SAVE = 50


def open_store(run_id: str) -> CheckpointStore:
    """Pick the store from the environment that the entrypoint prepared."""
    local = os.environ.get("TEMPER_STORE_DIR")
    if local:
        return LocalStore(Path(local), run_id)
    repo = os.environ.get("TEMPER_CKPT_REPO")
    if not repo:
        raise RuntimeError("set TEMPER_CKPT_REPO, or TEMPER_STORE_DIR for a local store")
    store = HubStore(repo, run_id)
    store.require_private()
    return store


def find_latest(
    run_id: str,
    destination: Path,
    identity: Mapping[str, Any],
    store: CheckpointStore | None = None,
) -> Restored | None:
    """Return the newest valid checkpoint for a run, downloaded and verified."""
    return restore_latest(store or open_store(run_id), destination, identity)


def should_save(step: int, every: int, milestones: frozenset[int] = frozenset()) -> bool:
    """Save at step 50, on the regular interval and at named milestones."""
    return step > 0 and (step == EARLY_SAVE or step % every == 0 or step in milestones)


class HubCheckpointCallback(TrainerCallback):
    """Uploads each checkpoint directory that a Hugging Face Trainer writes.

    The trainer already restores its sampler by skipping consumed batches, so the manifest records
    the consumed row count for auditing and for custom loops.
    """

    def __init__(
        self,
        writer: CheckpointWriter,
        *,
        rows_per_update: int,
        dataset_rows: int,
        every: int = 200,
        milestones: frozenset[int] = frozenset(),
        pins: Mapping[int, str] | None = None,
    ) -> None:
        self._writer = writer
        self._rows = rows_per_update
        self._dataset = dataset_rows
        self._every = every
        self._milestones = milestones
        self._pins = dict(pins or {})  # steps whose checkpoints outlive the rolling retention
        self._stop_requested = False
        self.last_revision: str | None = None
        self.last_step: int | None = None

    def request_stop(self) -> None:
        """Ask for a checkpoint and a stop at the next optimizer boundary."""
        self._stop_requested = True

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._writer.begin(state.global_step)
        return control

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        if self._stop_requested:
            control.should_save = True
            control.should_training_stop = True
        elif should_save(state.global_step, self._every, self._milestones):
            control.should_save = True
        return control

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        directory = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        rng = [p.name for p in directory.iterdir() if re.match(r"rng_state.*\.pth$", p.name)]
        consumed = state.global_step * self._rows
        self.last_revision = self._writer.save(
            directory,
            Position(state.global_step, consumed % self._dataset, consumed // self._dataset),
            rng,
        )
        self.last_step = state.global_step
        if name := self._pins.get(state.global_step):
            self._writer.select(name, state.global_step, self.last_revision)
        return control
