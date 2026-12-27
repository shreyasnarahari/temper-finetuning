"""One generation campaign: what is sampled, which rows count and when to stop."""

import os
from collections.abc import Mapping
from decimal import Decimal
from math import ceil, floor
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from temper_sandbox.core.hashing import stable_hash
from temper_sandbox.core.identity import sandbox_hash
from temper_sandbox.core.records import SCHEMA_VERSION
from temper_sandbox.core.splits import HELDOUT_DOMAIN, SplitError, split_of
from temper_sandbox.domains import TRAINING_DOMAINS

from .overlap import EvaluationIndex
from .parsers import PARSER_VERSION, Family
from .provenance import prohibited
from .text import NORMALIZER

ENGINE_VERSION = 1
STORE_VARIABLE = "TEMPER_ENGINE_STORE"

# These change how fast or how long a campaign runs, never which rows it would produce.
OPERATIONAL = frozenset(
    {"max_in_flight", "backup_interval_seconds", "infrastructure_retries", "limits"}
)
# Mounts where SQLite locking is unreliable, including Windows drives under WSL.
SHARED_FILESYSTEMS = ("9p", "drvfs", "nfs", "nfs4", "cifs", "smb3", "fuse", "virtiofs")

Behavior = Literal["no_call", "clarify", "parallel", "three_calls", "error_recovery"]
BEHAVIORS: tuple[Behavior, ...] = (
    "no_call",
    "clarify",
    "parallel",
    "three_calls",
    "error_recovery",
)


class ConfigError(ValueError):
    """The campaign cannot start as configured."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _share(value: float) -> Decimal:
    return Decimal(str(value))  # 0.15 * 6000 must be exactly 900


class Quotas(_Section):
    minimum: dict[Behavior, float]
    template_share: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _fits_in_one_population(self) -> "Quotas":
        if any(not 0 <= share <= 1 for share in self.minimum.values()):
            raise ValueError("a quota is a share between 0 and 1")
        if sum(map(_share, self.minimum.values())) > 1:
            raise ValueError("the minimum shares add up to more than the whole population")
        return self

    def minima(self, rows: int) -> dict[str, int]:
        return {name: ceil(_share(share) * rows) for name, share in self.minimum.items()}

    def template_cap(self, rows: int) -> int:
        return floor(_share(self.template_share) * rows)


class Teacher(_Section):
    served_name: str
    kind: Literal["served", "scripted"] = "served"
    model: str
    revision: str
    family: Family = "gemma4"
    precision: str
    # Digest of {file name: SHA-256} over the safetensors files at this revision, as the Hub lists
    # them. The precision is applied while loading, so no separate quantized file exists.
    weights_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    serve_job: str | None = None

    @model_validator(mode="after")
    def _is_allowed_and_pinned(self) -> "Teacher":
        if prohibited([self.model, self.served_name]):
            raise ValueError(f"{self.model} may not generate training data")
        if self.kind == "served" and (
            len(self.revision) != 40 or set(self.revision) - set("0123456789abcdef")
        ):
            raise ValueError("pin the teacher to a full commit hash")
        return self

    @property
    def model_id(self) -> str:
        return f"{self.model}@{self.revision}#{self.precision}"


class Routing(_Section):
    """Templates that the primary teacher rarely solves go to the fallback teacher."""

    below: float = Field(default=0.30, ge=0, le=1)
    after_scored: int = Field(default=30, ge=1)


class Limits(_Section):
    max_attempts: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    stale_batches: int = Field(default=20, ge=1)


class Campaign(_Section):
    campaign: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]*$")
    version: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]*$")
    namespace: str = ""  # keeps trajectory IDs of trial campaigns apart from the main one
    split: Literal["train"] = "train"
    domains: tuple[str, ...] = TRAINING_DOMAINS
    tasks: tuple[str, ...] | None = None  # a fixed list instead of quota-driven proposals
    license: str = Field(min_length=1)
    seed: int = Field(ge=0)
    proposal_batch_size: int = Field(ge=1)
    sample_temperatures: tuple[float, ...] = Field(min_length=1)
    top_p: float = Field(gt=0, le=1)
    top_k: int = Field(ge=1)
    max_tokens_per_turn: int = Field(default=1024, ge=1)
    max_model_len: int = Field(default=16384, ge=2)
    max_in_flight: int = Field(default=64, ge=1)
    rollout_deadline_seconds: float = Field(default=120, gt=0)
    infrastructure_retries: int = Field(default=0, ge=0)
    target_verified: int = Field(ge=1)
    quotas: Quotas | None
    audit_every: int = Field(ge=1)
    audit_sample: int = Field(ge=1)
    reviewer: Literal["human", "scripted"] = "human"
    backup_interval_seconds: float = Field(default=600, gt=0)
    routing: Routing = Routing()
    limits: Limits
    teacher: Teacher
    fallback: Teacher | None = None
    evaluation: str = "configs/eval/suites.yaml"
    require_frozen_evaluation: bool = True

    @model_validator(mode="after")
    def _is_consistent(self) -> "Campaign":
        if HELDOUT_DOMAIN in self.domains or set(self.domains) - set(TRAINING_DOMAINS):
            raise ValueError(f"domains must be training domains, never {HELDOUT_DOMAIN}")
        for task_id in self.tasks or ():
            parts = task_id.split("/")
            if len(parts) != 3 or parts[0] not in self.domains:
                raise ValueError("a listed task is outside the campaign's domains")
            try:
                seed = int(parts[2])
                split = split_of(seed)
            except (ValueError, SplitError) as error:
                raise ValueError(f"{task_id} is not a training task: {error}") from error
            if split != "train":
                raise ValueError(f"{task_id} belongs to {split}, not train")
        if self.reviewer == "scripted" and self.teacher.kind != "scripted":
            raise ValueError("a person must audit the output of a real teacher")
        if self.fallback and self.fallback.served_name == self.teacher.served_name:
            raise ValueError("the two teachers need different served names")
        if self.max_tokens_per_turn >= self.max_model_len:
            raise ValueError("the reply budget does not fit in the model's context")
        return self

    def identity(self, evaluation: EvaluationIndex) -> dict[str, Any]:
        """Everything that decides which rows this campaign produces."""
        return {
            "config": self.model_dump(mode="json", exclude=set(OPERATIONAL)),
            "sandbox_hash": sandbox_hash(),
            "schema_version": SCHEMA_VERSION,
            "engine_version": ENGINE_VERSION,
            "parser_version": PARSER_VERSION,
            "normalizer": NORMALIZER,
            "evaluation": {"suite_id": evaluation.suite_id, "digest": evaluation.digest},
        }

    def digest(self, evaluation: EvaluationIndex) -> str:
        return stable_hash(self.identity(evaluation))

    def teachers(self) -> dict[str, Teacher]:
        found = {"primary": self.teacher}
        return found | ({"fallback": self.fallback} if self.fallback else {})


def load_campaign(path: Path) -> Campaign:
    return Campaign.model_validate(yaml.safe_load(path.read_text("utf-8")))


def filesystem_of(path: Path, mounts: str) -> str:
    """The type of the mount that holds a path, from the text of /proc/mounts."""
    best, kind = "", ""
    for line in mounts.splitlines():
        _, point, name, *_ = line.split()
        point = point.replace("\\040", " ")
        inside = path == Path(point) or Path(point) in path.parents
        if inside and len(point) >= len(best):
            best, kind = point, name
    return kind


def store_directory(
    campaign: Campaign, override: Path | None = None, environment: Mapping[str, str] = os.environ
) -> Path:
    """A writable directory on a local disk. SQLite files on a shared mount can be corrupted."""
    chosen = override or environment.get(STORE_VARIABLE)
    base = Path(chosen) if chosen else Path.home() / ".cache" / "temper" / "engine"
    return local_directory(base / campaign.campaign, STORE_VARIABLE)


def local_directory(path: Path, variable: str) -> Path:
    """Create a directory for SQLite files, or refuse a mount on which their locks do not work."""
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=True)
    mounts = Path("/proc/mounts")
    kind = filesystem_of(path, mounts.read_text("utf-8")) if mounts.exists() else ""
    if kind.split(".")[0] in SHARED_FILESYSTEMS:
        raise ConfigError(f"{path} is on a {kind} mount; set {variable} to a local disk")
    if not os.access(path, os.W_OK):
        raise ConfigError(f"{path} is not writable")
    return path
