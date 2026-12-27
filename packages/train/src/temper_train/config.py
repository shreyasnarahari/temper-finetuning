"""One fine-tuning run: every setting that decides what the next update does."""

from math import ceil
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator
from temper_engine.provenance import prohibited

SUBSETS = ("all", "hard", "prefix", "no-call-ablation")
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
# These decide where a run is saved or scored, never what it learns.
OPERATIONAL = {"run", "purpose", "save_every", "milestone_rows", "dev_rows"}


class ConfigError(ValueError):
    """The run cannot start as configured."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Base(_Section):
    repository: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    storage: Literal["bf16", "nf4"]  # nf4 is double-quantized, with bf16 arithmetic

    @model_validator(mode="after")
    def _is_allowed(self) -> "Base":
        if prohibited([self.repository]):
            raise ValueError(f"{self.repository} may not be trained")
        return self


class Data(_Section):
    mixture: Path
    parent: Path
    subset: Literal["all", "hard", "prefix", "no-call-ablation"]
    rows: PositiveInt
    # Digest of the ordered row IDs. A real run needs it, so that a rebuilt mixture is noticed.
    order_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class Adapter(_Section):
    rank: PositiveInt
    alpha: PositiveInt
    dropout: float = Field(default=0.0, ge=0, lt=1)
    targets: tuple[str, ...] = TARGETS


class Optimizer(_Section):
    name: Literal["paged_adamw_8bit", "adamw_8bit", "adamw_torch"]
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(default=0.01, ge=0)
    max_grad_norm: float = Field(default=1.0, gt=0)


class SftConfig(_Section):
    run: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,47}$")
    purpose: str = ""
    families: Path = Path("configs/train/families.yaml")
    family: str
    loader: Literal["unsloth", "transformers"] = "unsloth"
    base: Base
    data: Data
    adapter: Adapter
    optimizer: Optimizer
    context: PositiveInt
    micro_batch: PositiveInt
    accumulation: PositiveInt
    epochs: PositiveInt
    warmup_share: float = Field(default=0.03, ge=0, lt=1)
    seed: int = 3407
    # Neighbors in a packed row are only separate with attention masks that the trainer does not
    # build for these models. tests/train/data/test_masks.py shows the leak.
    packing: Literal[False] = False
    save_every: PositiveInt = 200
    milestone_rows: tuple[PositiveInt, ...] = ()
    dev_rows: tuple[PositiveInt, ...] = ()

    @model_validator(mode="after")
    def _schedule_is_whole(self) -> "SftConfig":
        total = self.data.rows * self.epochs
        for name in ("milestone_rows", "dev_rows"):
            rows = getattr(self, name)
            if list(rows) != sorted(set(rows)) or any(row > total for row in rows):
                raise ValueError(f"{name} must rise and stay within {total} rows")
        return self

    @property
    def effective_batch(self) -> int:
        return self.micro_batch * self.accumulation

    @property
    def total_rows(self) -> int:
        return self.data.rows * self.epochs

    @property
    def updates(self) -> int:
        return ceil(self.total_rows / self.effective_batch)

    @property
    def warmup_updates(self) -> int:
        return ceil(self.warmup_share * self.updates)

    def update_at(self, rows: int) -> int:
        """The first update after which at least this many rows were consumed."""
        return ceil(rows / self.effective_batch)

    @property
    def milestones(self) -> dict[int, str]:
        """Updates whose checkpoints are kept for good, with the name of each pin."""
        rows = sorted({*self.milestone_rows, *self.dev_rows, self.total_rows})
        return {self.update_at(count): f"rows-{count:06d}" for count in rows}

    def identity(self, order_sha256: str, tokenizer: dict[str, str]) -> dict[str, Any]:
        """What must be equal for a checkpoint to continue."""
        document = self.model_dump(mode="json", exclude=OPERATIONAL | {"families"})
        document["data"] = {
            "subset": self.data.subset,
            "rows": self.data.rows,
            "order_sha256": order_sha256,
        }
        return {
            "stage": "sft",
            "config": document,
            "tokenizer": dict(tokenizer),
            "updates": self.updates,
            "warmup_updates": self.warmup_updates,
            "effective_batch": self.effective_batch,
        }


def load_sft(path: Path) -> SftConfig:
    return SftConfig.model_validate(yaml.safe_load(path.read_text("utf-8")))


def resolved(config: SftConfig, identity: dict[str, Any]) -> dict[str, Any]:
    """Everything a reader needs to repeat the run, with the derived numbers spelled out."""
    return {
        "config": config.model_dump(mode="json"),
        "derived": {
            "effective_batch": config.effective_batch,
            "updates": config.updates,
            "warmup_updates": config.warmup_updates,
            "milestones": {str(k): v for k, v in config.milestones.items()},
            "dev_updates": [config.update_at(rows) for rows in config.dev_rows],
        },
        "training_identity": identity,
    }
