"""Supervised fine-tuning with exact row order, portable checkpoints and planned stops."""

import json
import math
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from temper_engine.dataset import MANIFEST, ids_sha256
from temper_sandbox.core.rng import make_rng

from .checkpoint import CheckpointWriter, Restored, restore_latest
from .config import ConfigError, SftConfig, resolved
from .data.collate import collate
from .data.families import TextFamily, load_specs, open_family
from .data.masking import Example, build, show
from .data.rows import conversation, load_records, read_subset
from .exits import DONE, INTERRUPTED, PLANNED_STOP
from .hub_ckpt import HubCheckpointCallback, TrainerCallback
from .identity import digest
from .models import inventory, load_model
from .scratch.lora import Match
from .smoke import StopFlag
from .store import CheckpointStore

LOSS_LIMIT = 100.0  # the source plan's sign of broken accumulation or masking


class TrainingHaltedError(RuntimeError):
    """The loss is not usable. The last checkpoint is still good."""


@dataclass(frozen=True)
class TrainingData:
    ids: list[str]
    order_sha256: str
    examples: list[Example]
    family: TextFamily


def load_data(config: SftConfig, root: Path, family: TextFamily | None = None) -> TrainingData:
    """Tokenize the subset in its fixed order. No row is ever cut to fit."""
    for path in (config.data.mixture, config.data.parent):
        if not (root / path / MANIFEST).exists():
            raise ConfigError(f"{root / path} is missing; build or download it first")
    ids, order = read_subset(root / config.data.mixture, config.data.subset)
    if len(ids) != config.data.rows:
        raise ConfigError(f"{config.data.subset} has {len(ids)} rows, not {config.data.rows}")
    if config.data.order_sha256 not in (None, order):
        raise ConfigError(f"the row order is {order}, the config pins {config.data.order_sha256}")
    family = family or open_family(load_specs(root / config.families)[config.family])
    records = load_records(root / config.data.mixture, root / config.data.parent, ids)
    return prepare(config, ids, [conversation(record) for record in records], family)


def prepare(
    config: SftConfig, ids: Sequence[str], conversations: Sequence[Any], family: TextFamily
) -> TrainingData:
    examples = [build(family, messages, tools) for messages, tools in conversations]
    for name, example in zip(ids, examples, strict=True):
        if len(example.input_ids) > config.context:
            raise ConfigError(f"{name} has {len(example.input_ids)} tokens, over {config.context}")
    return TrainingData(list(ids), ids_sha256(ids), examples, family)


def consumption(rows: int, epochs: int, seed: int) -> list[int]:
    """Row numbers in the order they are used. The first epoch follows the mixture itself."""
    order: list[int] = []
    for epoch in range(epochs):
        numbers = list(range(rows))
        if epoch:
            make_rng(seed, "sft", "epoch", str(epoch)).shuffle(numbers)
        order += numbers
    return order


class _Monitor(TrainerCallback):
    """Writes one trace row per update, stops on a broken loss and honours planned stops."""

    def __init__(self, run: "_Run") -> None:
        self.run = run
        self.started = time.perf_counter()

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.started = time.perf_counter()

    def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any) -> None:
        if not logs or "loss" not in logs:
            return
        run, loss = self.run, float(logs["loss"])
        window, run.window = run.window, []
        run.trace(
            {
                "update": state.global_step,
                "input_ids": [run.data.ids[index] for index, _ in window],
                "supervised_tokens": sum(count for _, count in window),
                "rows": min(state.global_step * run.config.effective_batch, run.config.total_rows),
                "lr": logs.get("learning_rate"),
                "loss": loss,
                "grad_norm": logs.get("grad_norm"),
                "seconds": round(time.perf_counter() - self.started, 3),
                **_peak_memory(),
            }
        )
        if not math.isfinite(loss) or loss >= LOSS_LIMIT:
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


def _peak_memory() -> dict[str, int]:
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
class _Run:
    config: SftConfig
    data: TrainingData
    output: Path
    writer: CheckpointWriter
    saver: HubCheckpointCallback
    stop: StopFlag
    stop_after: int | None
    restored: Restored | None
    identity_sha256: str
    window: list[tuple[int, int]]
    interrupted: bool = False

    def trace(self, row: dict[str, Any]) -> None:
        with open(self.output / "trace.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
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
            "data_sha256": self.data.order_sha256,
            "training_identity_sha256": self.identity_sha256,
        }
        partial = self.output / ".progress.json"
        partial.write_text(json.dumps(document, sort_keys=True), "utf-8")
        partial.replace(self.output / "progress.json")


def _arguments(config: SftConfig, output: Path, precision: str) -> Any:
    from trl import SFTConfig

    return SFTConfig(
        output_dir=str(output / "trainer"),
        run_name=config.run,
        max_steps=config.updates,  # always the whole run, so a segment never bends the schedule
        per_device_train_batch_size=config.micro_batch,
        gradient_accumulation_steps=config.accumulation,
        learning_rate=config.optimizer.learning_rate,
        weight_decay=config.optimizer.weight_decay,
        max_grad_norm=config.optimizer.max_grad_norm,
        optim=config.optimizer.name,
        lr_scheduler_type="cosine",
        warmup_steps=config.warmup_updates,
        bf16=precision == "bf16",
        fp16=False,
        seed=config.seed,
        data_seed=config.seed,
        logging_steps=1,
        logging_nan_inf_filter=False,  # by default a NaN is replaced by the average so far
        save_strategy="no",  # the callback decides
        save_total_limit=2,  # local copies only; the store has its own retention
        report_to=["wandb"] if os.environ.get("WANDB_API_KEY") else [],
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=None,
        packing=False,
        gradient_checkpointing=precision == "bf16",
        disable_tqdm=True,
        use_cpu=not torch.cuda.is_available(),
    )


def _trainer(model: Any, run: _Run, precision: str) -> Any:
    from datasets import Dataset
    from torch.utils.data import SequentialSampler
    from trl import SFTTrainer

    config, data = run.config, run.data
    pad = data.family.token_id(data.family.spec.pad)

    class OrderedTrainer(SFTTrainer):  # type: ignore[misc]
        """Uses rows exactly in the given order and notes which ones really arrived."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            # Gemma 4 says False here, because its own forward ignores the token count. TRL computes
            # the loss itself and needs that count. Without it every microbatch weighs the same,
            # however few tokens it has.
            self.model_accepts_loss_kwargs = True

        def _get_train_sampler(self, train_dataset: Any = None) -> Any:
            return SequentialSampler(train_dataset or self.train_dataset)

        def compute_loss(self, model: Any, inputs: Any, *args: Any, **kwargs: Any) -> Any:
            if kwargs.get("num_items_in_batch") is None:
                raise ConfigError("the trainer did not count the supervised tokens of this update")
            rows = inputs.pop("row_index").tolist()
            counts = (inputs["labels"][:, 1:] != -100).sum(dim=1).tolist()
            run.window += zip(rows, counts, strict=True)
            return super().compute_loss(model, inputs, *args, **kwargs)

    order = consumption(len(data.ids), config.epochs, config.seed)
    dataset = Dataset.from_dict(
        {
            "input_ids": [data.examples[i].input_ids for i in order],
            "labels": [data.examples[i].labels for i in order],
            "row_index": order,
        }
    )
    return OrderedTrainer(
        model=model,
        args=_arguments(config, run.output, precision),
        train_dataset=dataset,
        data_collator=lambda rows: collate(rows, pad),
        processing_class=_tokenizer(data.family),
        callbacks=[_Monitor(run), run.saver],
    )


def _tokenizer(family: TextFamily) -> Any:
    from transformers import PreTrainedTokenizerFast

    spec = family.spec
    return PreTrainedTokenizerFast(
        tokenizer_object=family.tokenizer,
        bos_token=spec.bos,
        eos_token=spec.eos,
        pad_token=spec.pad,
        padding_side="right",
    )


def write_samples(data: TrainingData, output: Path, count: int = 5) -> list[str]:
    """Rendered rows with every ignored token as an underscore, for reading and for W&B."""
    samples = [show(data.family, example) for example in data.examples[:count]]
    document = [
        {"row_id": name, "masked": text} for name, text in zip(data.ids, samples, strict=False)
    ]
    text = json.dumps(document, indent=1, ensure_ascii=False)
    (output / "samples.json").write_text(text + "\n", "utf-8")
    return samples


def _publish_samples(data: TrainingData, samples: list[str]) -> None:
    if not os.environ.get("WANDB_API_KEY"):
        return
    import wandb

    if wandb.run is not None:
        rows = [list(row) for row in zip(data.ids, samples, strict=False)]
        wandb.log({"rendered": wandb.Table(columns=["row_id", "masked"], data=rows)})


Loader = Callable[[SftConfig], tuple[Any, list[Match]]]


def run_sft(
    config: SftConfig,
    data: TrainingData,
    store: CheckpointStore,
    *,
    attempt_id: str,
    output_dir: Path,
    resume: bool,
    stop_after: int | None = None,
    stop: StopFlag | None = None,
    loader: Loader = load_model,
    callbacks: Sequence[Any] = (),
) -> int:
    """Train to the end of the schedule, or stop early with a complete checkpoint.

    `stop_after` is a milestone update, for scoring the model in between. A job that reaches its
    time limit gets a signal from the entrypoint, which sets `stop`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    identity = config.identity(data.order_sha256, data.family.digests)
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
        dataset_rows=len(data.ids),
        every=config.save_every,
        milestones=frozenset(config.milestones),
        pins=config.milestones,
    )
    run = _Run(
        config=config,
        data=data,
        output=output_dir,
        writer=writer,
        saver=saver,
        stop=stop or StopFlag(),
        stop_after=stop_after,
        restored=restored,
        identity_sha256=digest(identity),
        window=[],
    )
    done = restored.step if restored else 0
    if restored and (name := config.milestones.get(done)) and not writer.is_selected(name):
        # The previous attempt was killed between saving this milestone and pinning it.
        writer.select(name, done, restored.revision)
    run.progress(done)
    if done >= config.updates or (stop_after is not None and done >= stop_after):
        # Nothing is left to do, so the base model is not even downloaded.
        return DONE if done >= config.updates else PLANNED_STOP

    samples = write_samples(data, output_dir)
    model, matches = loader(config)
    report = inventory(model, matches, config)
    (output_dir / "inventory.json").write_text(json.dumps(report, indent=1) + "\n", "utf-8")
    trainer = _trainer(model, run, "bf16" if torch.cuda.is_available() else "fp32")
    for callback in callbacks:
        trainer.add_callback(callback)
    _publish_samples(data, samples)
    trainer.train(resume_from_checkpoint=str(restored.directory) if restored else None)
    step = trainer.state.global_step
    run.progress(step)
    if step >= config.updates:
        return DONE
    return INTERRUPTED if run.interrupted else PLANNED_STOP
