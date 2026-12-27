"""One training run: every setting that decides what the next update does."""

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
SHA256, REVISION = r"^[0-9a-f]{64}$", r"^[0-9a-f]{40}$"
RUN = r"^[a-z0-9][a-z0-9-]{0,47}$"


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


class RunConfig(_Section):
    """What every stage needs to load a model, train it and save it."""

    run: str = Field(pattern=RUN)
    purpose: str = ""
    families: Path = Path("configs/train/families.yaml")
    family: str
    loader: Literal["unsloth", "transformers"] = "unsloth"
    base: Base
    adapter: Adapter
    optimizer: Optimizer
    context: PositiveInt
    seed: int = 3407
    save_every: PositiveInt = 200

    @property
    def updates(self) -> int:
        raise NotImplementedError

    @property
    def effective_batch(self) -> int:
        """Rows that one update consumes."""
        raise NotImplementedError

    @property
    def milestones(self) -> dict[int, str]:
        raise NotImplementedError


class SftConfig(RunConfig):
    data: Data
    micro_batch: PositiveInt
    accumulation: PositiveInt
    epochs: PositiveInt
    warmup_share: float = Field(default=0.03, ge=0, lt=1)
    # Neighbors in a packed row are only separate with attention masks that the trainer does not
    # build for these models. tests/train/data/test_masks.py shows the leak.
    packing: Literal[False] = False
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


# M5


class ParentAdapter(_Section):
    """The selected SFT checkpoint that a run continues from. Copied from selection.json."""

    run: str = Field(pattern=RUN)
    step: PositiveInt | None = None
    revision: str | None = Field(default=None, pattern=REVISION)
    adapter_sha256: str | None = Field(default=None, pattern=SHA256)

    def pinned(self) -> tuple[int, str, str]:
        if self.step is None or self.revision is None or self.adapter_sha256 is None:
            raise ConfigError(
                f"the parent checkpoint of {self.run} is not pinned; M4 has to select one first"
            )
        return self.step, self.revision, self.adapter_sha256


class Sampling(_Section):
    dataset: Path  # the frozen version whose tasks are attempted
    dataset_sha256: str | None = Field(default=None, pattern=SHA256)
    served_name: str
    temperature: float = Field(default=0.8, gt=0)
    top_p: float = Field(default=1.0, gt=0, le=1)
    max_tokens: PositiveInt = 1024
    attempts: PositiveInt = 4
    retries: PositiveInt = 3
    exclude: tuple[str, ...] = ()  # for example the dev task of the loading test


class PairRules(_Section):
    imports: Path
    per_task: PositiveInt = 2
    target: PositiveInt = 6000
    imported: PositiveInt = 2000
    imported_share: float = Field(default=1 / 3, ge=0, lt=1)


class PairData(_Section):
    path: Path
    rows: PositiveInt | None = None
    order_sha256: str | None = Field(default=None, pattern=SHA256)


class Diagnostic(_Section):
    """A fixed panel of training pairs, scored without learning from them."""

    pairs: PositiveInt = 64
    every: PositiveInt = 25


class Branch(_Section):
    """Continue another run's checkpoint with a changed objective. All else must stay equal."""

    run: str = Field(pattern=RUN)
    step: PositiveInt
    revision: str = Field(pattern=REVISION)
    reason: str = Field(min_length=10)


LossType = Literal["sigmoid", "sft"]
# The only settings in which a branch may differ from the run it continues. The learning rate is not
# one of them: the restored scheduler would silently keep the old one.
BRANCHED = frozenset({"beta", "loss_types", "loss_weights"})


class DpoConfig(RunConfig):
    parent: ParentAdapter
    sampling: Sampling
    pairs: PairRules
    data: PairData
    beta: float = Field(default=0.1, gt=0)
    loss_types: tuple[LossType, ...] = ("sigmoid",)
    loss_weights: tuple[float, ...] = (1.0,)
    micro_batch: PositiveInt = 1
    accumulation: PositiveInt = 32
    warmup_share: float = Field(default=0.1, ge=0, lt=1)
    diagnostic: Diagnostic = Diagnostic()
    branch: Branch | None = None

    @model_validator(mode="after")
    def _objective_is_complete(self) -> "DpoConfig":
        if len(self.loss_types) != len(self.loss_weights) or "sigmoid" not in self.loss_types:
            raise ValueError("every loss term needs a weight, and sigmoid must be one of them")
        if self.data.rows is not None and self.data.rows % self.micro_batch:
            # TRL averages each microbatch, so a smaller last one would weigh its pairs more.
            raise ValueError("the number of pairs must be a multiple of micro_batch")
        return self

    @property
    def rows(self) -> int:
        if self.data.rows is None:
            raise ConfigError("data.rows is not set; `temper-train pairs` prints it")
        return self.data.rows

    @property
    def effective_batch(self) -> int:
        return self.micro_batch * self.accumulation

    @property
    def updates(self) -> int:
        """One epoch. The last update may hold fewer pairs."""
        return ceil(self.rows / self.effective_batch)

    @property
    def warmup_updates(self) -> int:
        return ceil(self.warmup_share * self.updates)

    @property
    def milestones(self) -> dict[int, str]:
        return {ceil(self.updates / 2): "midpoint", self.updates: "final"}

    def identity(self, order_sha256: str, tokenizer: dict[str, str]) -> dict[str, Any]:
        outside = {"families", "sampling", "pairs", "data", "diagnostic", "branch"}
        document = self.model_dump(mode="json", exclude=OPERATIONAL | outside)
        return {
            "stage": "dpo",
            "config": document,
            "data": {"rows": self.rows, "order_sha256": order_sha256},
            "tokenizer": dict(tokenizer),
            "updates": self.updates,
            "reference": "base model, adapter disabled",
        }


# M6


class PromptData(_Section):
    path: Path
    ids_sha256: str | None = Field(default=None, pattern=SHA256)


class PromptRules(_Section):
    """How `temper-train prompts` cuts the verified trajectories of a frozen version."""

    dataset: Path
    dataset_sha256: str | None = Field(default=None, pattern=SHA256)
    count: PositiveInt = 2000
    per_template: PositiveInt = 40


class RewardSpec(_Section):
    """Weights of the reward parts. Another number or predicate is another version."""

    version: str = "r1"
    success: float = 1.0
    format: float = 0.2
    arguments: float = 0.2
    extra_step: float = -0.05
    no_call: float = -0.5
    clarify: float = -0.5


class Curriculum(_Section):
    """Prompts that the current policy sometimes solves. The others give no gradient."""

    attempts: PositiveInt = 8
    lowest: PositiveInt = 1
    highest: PositiveInt = 7
    screen: PositiveInt = 400  # prompts tried before each epoch
    passes: PositiveInt = 2  # uses of an admitted prompt before the next screening

    @model_validator(mode="after")
    def _leaves_room(self) -> "Curriculum":
        if not self.lowest <= self.highest < self.attempts:
            raise ValueError("an admitted prompt must neither always pass nor always fail")
        return self


class GrpoConfig(RunConfig):
    parent: ParentAdapter
    prompts: PromptRules | None = None
    data: PromptData
    prompt_tokens: PositiveInt = 2048
    completion_tokens: PositiveInt = 1024
    completions: int = Field(default=16, ge=2)  # per prompt
    prompts_per_update: PositiveInt = 4
    generation_batch: PositiveInt = 16  # sequences generated at once
    temperature: float = Field(default=1.0, gt=0)
    top_p: float = Field(default=1.0, gt=0, le=1)
    epsilon: float = Field(default=0.2, gt=0)
    epsilon_high: float = Field(default=0.28, gt=0)
    # A KL term needs its own experiment with a defined reference.
    beta: Literal[0.0] = 0.0
    curriculum: Curriculum = Curriculum()
    reward: RewardSpec = RewardSpec()
    total_updates: PositiveInt = 800
    warmup_updates: int = Field(default=10, ge=0)
    milestone_updates: tuple[PositiveInt, ...] = (400, 600)
    save_every: PositiveInt = 100
    review_every: PositiveInt = 100
    review_rows: PositiveInt = 20

    @model_validator(mode="after")
    def _fits(self) -> "GrpoConfig":
        if self.prompt_tokens + self.completion_tokens > self.context:
            raise ValueError("a full prompt and completion do not fit in the context")
        if any(step > self.total_updates for step in self.milestone_updates):
            raise ValueError("a milestone lies after the last update")
        if self.adapter.dropout:
            raise ValueError("GRPO needs adapter dropout 0; the update uses current log-probs")
        return self

    @property
    def updates(self) -> int:
        return self.total_updates

    @property
    def effective_batch(self) -> int:
        return self.completions * self.prompts_per_update

    @property
    def milestones(self) -> dict[int, str]:
        steps = sorted({*self.milestone_updates, self.updates})
        return {step: f"update-{step:06d}" for step in steps}

    def identity(self, ids_sha256: str, tokenizer: dict[str, str]) -> dict[str, Any]:
        outside = {"families", "prompts", "data", "milestone_updates"}
        outside |= {"review_every", "review_rows"}
        document = self.model_dump(mode="json", exclude=OPERATIONAL | outside)
        return {
            "stage": "grpo",
            "config": document,
            "data": {"ids_sha256": ids_sha256},
            "tokenizer": dict(tokenizer),
            "updates": self.updates,
        }


def _load[C: RunConfig](kind: type[C], path: Path) -> C:
    return kind.model_validate(yaml.safe_load(path.read_text("utf-8")))


def load_sft(path: Path) -> SftConfig:
    return _load(SftConfig, path)


def load_dpo(path: Path) -> DpoConfig:
    return _load(DpoConfig, path)


def load_grpo(path: Path) -> GrpoConfig:
    return _load(GrpoConfig, path)


def resolved(config: RunConfig, identity: dict[str, Any]) -> dict[str, Any]:
    """Everything a reader needs to repeat the run, with the derived numbers spelled out."""
    derived: dict[str, Any] = {
        "effective_batch": config.effective_batch,
        "updates": config.updates,
        "warmup_updates": getattr(config, "warmup_updates", 0),
        "milestones": {str(k): v for k, v in config.milestones.items()},
    }
    if isinstance(config, SftConfig):
        derived["dev_updates"] = [config.update_at(rows) for rows in config.dev_rows]
    return {
        "config": config.model_dump(mode="json"),
        "derived": derived,
        "training_identity": identity,
    }
