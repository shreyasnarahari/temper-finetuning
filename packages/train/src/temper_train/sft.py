"""Supervised fine-tuning with exact row order, portable checkpoints and planned stops."""

import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from temper_engine.dataset import MANIFEST, ids_sha256
from temper_sandbox.core.rng import make_rng

from .config import ConfigError, RunConfig, SftConfig
from .data.collate import collate
from .data.families import TextFamily, load_specs, open_family
from .data.masking import Example, build, show
from .data.rows import conversation, load_records, read_subset
from .halting import StopFlag
from .models import inventory, load_model
from .runs import Monitor, Run, TrainingHaltedError, common_arguments, execute, precision
from .scratch.lora import Match
from .store import CheckpointStore

__all__ = ["Loader", "TrainingData", "TrainingHaltedError", "load_data", "prepare", "run_sft"]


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


def _describe(run: Run, logs: Mapping[str, Any], step: int) -> dict[str, Any]:
    config = run.config
    assert isinstance(config, SftConfig)
    return {
        "input_ids": [name for name, _ in run.window],
        "supervised_tokens": sum(count for _, count in run.window),
        "rows": min(step * config.effective_batch, config.total_rows),
    }


def _arguments(config: SftConfig, output: Path, precision: str) -> Any:
    from trl import SFTConfig

    return SFTConfig(
        **common_arguments(config, output, precision),
        per_device_train_batch_size=config.micro_batch,
        gradient_accumulation_steps=config.accumulation,
        lr_scheduler_type="cosine",
        warmup_steps=config.warmup_updates,
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=None,
        packing=False,
    )


def _trainer(model: Any, config: SftConfig, data: TrainingData, run: Run, precision: str) -> Any:
    from datasets import Dataset
    from torch.utils.data import SequentialSampler
    from trl import SFTTrainer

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
            run.window += zip((data.ids[row] for row in rows), counts, strict=True)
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
        processing_class=wrap_tokenizer(data.family),
        callbacks=[Monitor(run, _describe), run.saver],
    )


def wrap_tokenizer(family: TextFamily) -> Any:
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


Loader = Callable[[RunConfig], tuple[Any, list[Match]]]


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
    """See `runs.execute` for resuming, planned stops and the exit codes."""

    def start(run: Run) -> Any:
        samples = write_samples(data, output_dir)
        model, matches = loader(config)
        report = inventory(model, matches, config)
        (output_dir / "inventory.json").write_text(json.dumps(report, indent=1) + "\n", "utf-8")
        trainer = _trainer(model, config, data, run, precision())
        _publish_samples(data, samples)
        return trainer

    return execute(
        config,
        start,
        store,
        data_sha256=data.order_sha256,
        identity=config.identity(data.order_sha256, data.family.digests),
        dataset_rows=len(data.ids),
        attempt_id=attempt_id,
        output_dir=output_dir,
        resume=resume,
        stop_after=stop_after,
        stop=stop,
        callbacks=callbacks,
    )
