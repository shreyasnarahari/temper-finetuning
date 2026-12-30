"""What SFT, DPO and GRPO runs share: resuming, checkpoints, traces, planned stops and signals."""

import json
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from .checkpoint import CheckpointWriter, Restored, restore_latest
from .config import ConfigError, RunConfig, resolved
from .exits import DONE, INTERRUPTED, PLANNED_STOP
from .halting import StopFlag, TrainingHaltedError
from .hub_ckpt import HubCheckpointCallback, TrainerCallback
from .identity import digest
from .store import CheckpointStore

LOSS_LIMIT = 100.0  # the source plan's sign of broken accumulation or masking


class StoppedInsideUpdateError(RuntimeError):
    """A stop was requested before the next update had changed anything. The weights are still those
    of the last finished one."""


def peak_memory() -> dict[str, int]:
    """Since the last call. Reserved memory is what the card really has to provide."""
    if not torch.cuda.is_available():
        return {}
    peaks = {
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    torch.cuda.reset_peak_memory_stats()
    return peaks


@dataclass
class Run:
    """One attempt at a run, shared by the trainer and its callbacks."""

    config: RunConfig
    data_sha256: str
    output: Path
    saver: HubCheckpointCallback
    stop: StopFlag
    stop_after: int | None = None
    restored: Restored | None = None
    branched: bool = False  # `restored` belongs to another run
    identity_sha256: str = ""
    # Filled by the trainer during one update and written with its trace row.
    window: list[Any] = field(default_factory=list)
    interrupted: bool = False

    def append(self, name: str, row: Mapping[str, Any]) -> None:
        with open(self.output / name, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    def trace(self, row: Mapping[str, Any]) -> None:
        self.append("trace.jsonl", row)
        self.progress(row["update"])

    def progress(self, step: int) -> None:
        first = self.restored.step if self.restored else 0
        document = {
            "parent_revision": self.restored.revision if self.restored else None,
            "first_step": first,
            "last_step": step,
            "total_steps": self.config.updates,
            "checkpoint_step": self.saver.last_step or first,
            "checkpoint_revision": self.saver.last_revision
            or (self.restored.revision if self.restored else None),
            "data_sha256": self.data_sha256,
            "training_identity_sha256": self.identity_sha256,
        }
        partial = self.output / ".progress.json"
        partial.write_text(json.dumps(document, sort_keys=True), "utf-8")
        partial.replace(self.output / "progress.json")


# Run, trainer log and update number to the trace columns of one stage.
Describe = Callable[[Run, Mapping[str, Any], int], dict[str, Any]]


class Monitor(TrainerCallback):
    """Writes one trace row per update, stops on a broken loss and honours planned stops."""

    def __init__(self, run: Run, describe: Describe) -> None:
        self.run = run
        self.describe = describe
        self.started = time.perf_counter()

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.started = time.perf_counter()

    def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any) -> None:
        if not logs or "loss" not in logs:
            return
        run, loss = self.run, float(logs["loss"])
        columns = self.describe(run, logs, state.global_step)
        run.window = []
        run.trace(
            {
                "update": state.global_step,
                "lr": logs.get("learning_rate"),
                "loss": loss,
                "grad_norm": logs.get("grad_norm"),
                "seconds": round(time.perf_counter() - self.started, 3),
                **columns,
                **peak_memory(),
            }
        )
        if not math.isfinite(loss) or abs(loss) >= LOSS_LIMIT:
            # Raised before this update can be saved.
            raise TrainingHaltedError(
                f"loss {loss} at update {state.global_step}; check accumulation and masks, then "
                "continue from the last checkpoint"
            )

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        run = self.run
        if run.stop.requested:
            run.interrupted = state.global_step < run.config.updates
            run.saver.request_stop()
        if state.global_step == run.stop_after:
            control.should_save = control.should_training_stop = True
        return control


def common_arguments(config: RunConfig, output: Path, precision: str) -> dict[str, Any]:
    """Settings that must not differ between the stages."""
    return {
        "output_dir": str(output / "trainer"),
        "run_name": config.run,
        "max_steps": config.updates,  # always the whole run, so a segment never bends the schedule
        "learning_rate": config.optimizer.learning_rate,
        "weight_decay": config.optimizer.weight_decay,
        "max_grad_norm": config.optimizer.max_grad_norm,
        "optim": config.optimizer.name,
        "bf16": precision == "bf16",
        "fp16": False,
        "seed": config.seed,
        "data_seed": config.seed,
        "logging_steps": 1,
        "logging_nan_inf_filter": False,  # by default a NaN is replaced by the average so far
        "save_strategy": "no",  # the callback decides
        "save_total_limit": 2,  # local copies only; the store has its own retention
        "report_to": ["wandb"] if os.environ.get("WANDB_API_KEY") else [],
        "remove_unused_columns": False,
        "gradient_checkpointing": precision == "bf16",
        "disable_tqdm": True,
        "use_cpu": not torch.cuda.is_available(),
    }


def precision() -> str:
    return "bf16" if torch.cuda.is_available() else "fp32"


def execute(
    config: RunConfig,
    build: Callable[[Run], Any],
    store: CheckpointStore,
    *,
    data_sha256: str,
    identity: dict[str, Any],
    dataset_rows: int,
    attempt_id: str,
    output_dir: Path,
    resume: bool,
    stop_after: int | None = None,
    stop: StopFlag | None = None,
    callbacks: Sequence[Any] = (),
    branch: Callable[[], Restored] | None = None,
) -> int:
    """Train to the end of the schedule, or stop early with a complete checkpoint.

    `build` loads the model and returns its trainer. It is called only when work is left.
    `stop_after` is a milestone update, for scoring the model in between. A job that reaches its
    time limit gets a signal from the entrypoint, which sets `stop`.
    `branch` fetches the checkpoint of another run that a fresh run starts from.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    document = resolved(config, identity)
    (output_dir / "config.json").write_text(json.dumps(document, indent=2) + "\n", "utf-8")
    if stop_after is not None and stop_after not in config.milestones:
        raise ConfigError(f"a planned stop must be one of the milestones {config.milestones}")

    restored = None
    if resume:
        restored = restore_latest(store, output_dir / "restored", identity)
    elif any(path.startswith("checkpoints/") for path in store.list_files()):
        raise ConfigError("this run already has checkpoints; pass --resume or use a new run ID")
    writer = CheckpointWriter(store, attempt_id=attempt_id, identity=identity, restored=restored)
    saver = HubCheckpointCallback(
        writer,
        rows_per_update=config.effective_batch,
        dataset_rows=dataset_rows,
        every=config.save_every,
        milestones=frozenset(config.milestones),
        pins=config.milestones,
    )
    branched = restored is None and branch is not None
    if branched:
        assert branch is not None
        restored = branch()  # the writer keeps building on this run's own, still empty, branch
    run = Run(
        config=config,
        data_sha256=data_sha256,
        output=output_dir,
        saver=saver,
        stop=stop or StopFlag(),
        stop_after=stop_after,
        restored=restored,
        branched=branched,
        identity_sha256=digest(identity),
    )
    done = restored.step if restored else 0
    own = restored is not None and restored.revision == writer.head
    if own and (name := config.milestones.get(done)) and not writer.is_selected(name):
        # The previous attempt was killed between saving this milestone and pinning it.
        assert restored is not None
        writer.select(name, done, restored.revision)
    run.progress(done)
    if done >= config.updates or (stop_after is not None and done >= stop_after):
        # Nothing is left to do, so the base model is not even downloaded.
        return DONE if done >= config.updates else PLANNED_STOP

    trainer = build(run)
    for callback in callbacks:
        trainer.add_callback(callback)
    try:
        trainer.train(resume_from_checkpoint=str(restored.directory) if restored else None)
    except StoppedInsideUpdateError:
        run.interrupted = True
        _save_last_update(trainer, run)
    step = trainer.state.global_step
    run.progress(step)
    if step >= config.updates:
        return DONE
    return INTERRUPTED if run.interrupted else PLANNED_STOP


def _save_last_update(trainer: Any, run: Run) -> None:
    """Save the state after the last finished update, unless its checkpoint already exists."""
    step = trainer.state.global_step
    restored = run.restored.step if run.restored else None
    if step in (run.saver.last_step, restored):
        return
    trainer._save_checkpoint(trainer.model, trial=None)
    run.saver.on_save(trainer.args, trainer.state, trainer.control)
