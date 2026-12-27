"""One file per model in configs/export: its origin, its adapters and what gets built from them."""

from pathlib import Path
from typing import Any, Literal

import yaml
from artifacts import BuildError, Recipe
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, PrivateAttr, model_validator

Precision = Literal["bf16", "fp8", "awq", "q8_0", "q4_k_m"]
SHORT: dict[Precision, str] = {
    "bf16": "bf16",
    "fp8": "fp8",
    "awq": "awq",
    "q8_0": "q8",
    "q4_k_m": "q4",
}
SHA256, REVISION = r"^[0-9a-f]{64}$", r"^[0-9a-f]{40}$"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Base(_Section):
    repository: str
    revision: str = Field(pattern=REVISION)


class Adapter(_Section):
    """A checkpoint that an earlier plan selected. Copied from selection.json or decision.json."""

    stage: Literal["sft", "dpo", "grpo"]
    run: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,47}$")
    step: PositiveInt | None = None
    revision: str | None = Field(default=None, pattern=REVISION)
    adapter_sha256: str | None = Field(default=None, pattern=SHA256)
    evidence: str  # the file with the decision about it
    key: str | None = None  # its entry in comparisons.json, which holds several

    @property
    def pinned(self) -> bool:
        return None not in (self.step, self.revision, self.adapter_sha256)

    @property
    def id(self) -> str:
        return f"{self.stage}/{self.run}"


class Proof(_Section):
    """How close the merged model must stay to the live adapter.

    The weights are compared exactly. The logits also carry the noise of bf16 arithmetic, so their
    limit only has to tell a right model from one without its adapter, which leaves 1.0 of the
    adapter's effect. Right merges of toy models left up to 0.37 (docs/results/m7/README.md).
    """

    prompts: PositiveInt = 16
    new_tokens: PositiveInt = 48
    residual: float = Field(default=0.6, gt=0, lt=1)


class Calibration(_Section):
    """Training rows whose activations AWQ looks at. The manifest holds IDs, never text."""

    mixture: Path
    parent: Path
    manifest: Path
    sha256: str | None = Field(default=None, pattern=SHA256)
    tokens: PositiveInt = 2048


class GgufServing(_Section):
    """Memory of llama-server on a 48 GB card. Estimates until a real card has run them."""

    slots: PositiveInt = 8
    tokens: PositiveInt = 65536  # shared by all slots


class ExportConfig(_Section):
    _path: Path | None = PrivateAttr(default=None)
    model: str  # its entry in configs/train/families.yaml
    title: str
    prefix: str = Field(pattern=r"^[a-z0-9]+$")
    license: str
    base: Base
    adapters: tuple[Adapter, ...] = Field(min_length=1)  # in training order
    exploratory: str | None = None  # why the last adapter is released although it missed a gate
    builds: tuple[Precision, ...]
    reference: Precision  # the best build that fits on one 48 GB card
    context: PositiveInt = 16384
    proof: Proof = Proof()
    gguf: GgufServing = GgufServing()
    calibration: Calibration
    families: Path = Path("configs/train/families.yaml")
    llama_cpp: Path = Path("configs/export/llama_cpp.json")

    @model_validator(mode="after")
    def _is_consistent(self) -> "ExportConfig":
        if self.reference not in self.builds or len(set(self.builds)) != len(self.builds):
            raise ValueError("the reference must be one of the builds, and none may repeat")
        if self.adapters[0].stage != "sft":
            raise ValueError("training starts with SFT")
        return self

    def artifact(self, precision: Precision) -> str:
        return f"{self.prefix}-{SHORT[precision]}"

    @property
    def artifacts(self) -> dict[str, Precision]:
        return {self.artifact(precision): precision for precision in self.builds}

    @property
    def final(self) -> Adapter:
        """The only adapter that is merged. Later stages train the SFT adapter further, so the
        last one already contains it."""
        return self.adapters[-1]

    def lineage(self) -> dict[str, Any]:
        """Immutable identity of the base and the checkpoints, in training order."""
        keys = {"stage", "run", "revision", "step", "adapter_sha256"}
        return {
            "base": self.base.model_dump(),
            "adapters": [adapter.model_dump(include=keys) for adapter in self.adapters],
        }

    def merge_recipe(self, parents: dict[str, str], artifact: str = "") -> Recipe:
        settings = {"merge": 1, "lineage": self.lineage()}
        return Recipe(artifact or self.artifact("bf16"), "bf16", parents, settings)

    def pinned(self) -> tuple[int, str, str]:
        last = self.final
        if last.step is None or last.revision is None or last.adapter_sha256 is None:
            raise BuildError(
                f"the adapter of {last.run} is not pinned; {last.evidence} has to select one first"
            )
        return last.step, last.revision, last.adapter_sha256


def load_config(path: Path) -> ExportConfig:
    config = ExportConfig.model_validate(yaml.safe_load(path.read_text("utf-8")))
    config._path = path
    return config


def load_all(directory: Path) -> list[ExportConfig]:
    return [load_config(path) for path in sorted(directory.glob("*.yaml"))]


def document(config: ExportConfig) -> dict[str, Any]:
    return config.model_dump(mode="json")
