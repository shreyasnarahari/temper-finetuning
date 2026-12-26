"""Turn a job file into a fully specified launch without touching a provider or a credential."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from .config import CloudConfig, ImageManifest
from .money import HOUR, affordable_seconds, charge, format_usd, micro_usd
from .prices import Rate
from .spec import JobSpec, ProviderName

SEGMENT_SECONDS = 6 * HOUR
UPLOAD_SECONDS = 180  # placeholder until 01F measures a real checkpoint upload
MARGIN_SECONDS = 120
SERVE_API_KEY = "VLLM_API_KEY"

# Launcher controls. They change when a process stops, never what it computes.
_SWITCHES = {"--resume"}
_OPTIONS = {"--stop-after-checkpoint"}


class LaunchRefusedError(RuntimeError):
    """A limit forbids this launch."""


class ResumeMismatchError(RuntimeError):
    def __init__(self, changed: dict[str, tuple[Any, Any]]) -> None:
        self.changed = changed
        lines = [f"  {key}: saved={a!r} requested={b!r}" for key, (a, b) in changed.items()]
        super().__init__("this run was started with different settings:\n" + "\n".join(lines))


class ResolvedJob(JobSpec):
    """A job with every default materialized. Passes anywhere a JobSpec is accepted."""

    run_id: str
    attempt_id: str
    provider: ProviderName
    image_ref: str
    image_qualified: bool
    code_sha: str | None
    lock_sha256: str | None
    checkpoint_repo: str | None
    data_repo: str | None
    training_fields: dict[str, Any]
    training_identity: str
    stop_after_checkpoint: int | None = None


@dataclass(frozen=True)
class BudgetView:
    """Balances in micro-dollars at the moment of planning."""

    job_ceiling: int
    monthly_remaining: int
    run_spend: int = 0


@dataclass(frozen=True)
class SubmissionPlan:
    job: ResolvedJob
    rate: Rate
    limit_seconds: int  # the provider must have released the hardware by then
    work_seconds: int  # the last moment to ask the child for a checkpoint
    reserved: int
    limited_by: str
    submitted_at: datetime

    @property
    def stop_at(self) -> datetime:
        return self.submitted_at + timedelta(seconds=self.limit_seconds)


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def flatten(value: Any, prefix: str) -> dict[str, Any]:
    if isinstance(value, Mapping) and value:
        flat: dict[str, Any] = {}
        for key, item in value.items():
            flat.update(flatten(item, f"{prefix}.{key}"))
        return flat
    return {prefix: value}


def training_arguments(command: list[str]) -> list[str]:
    kept, skip = [], False
    for argument in command:
        if skip:
            skip = False
        elif argument in _OPTIONS:
            skip = True
        elif argument not in _SWITCHES and argument.split("=", 1)[0] not in _OPTIONS:
            kept.append(argument)
    return kept


def _training_fields(spec: JobSpec, root: Path) -> dict[str, Any]:
    """Everything in the job file that changes an update. Hardware and volumes stay out."""
    arguments = training_arguments(spec.command)
    fields: dict[str, Any] = {"image": spec.image, "command": arguments}
    fields.update(flatten(dict(spec.env), "env") if spec.env else {})
    for index, argument in enumerate(arguments):
        name, _, inline = argument.partition("=")
        if name != "--config":
            continue
        reference = inline or (arguments[index + 1] if index + 1 < len(arguments) else "")
        path = root / reference
        if not reference or not path.is_file():
            raise FileNotFoundError(f"training config {reference or '<missing>'} does not exist")
        fields.update(flatten(yaml.safe_load(path.read_text("utf-8")), "config"))
    return fields


def resolve_job(
    path: Path,
    provider_override: ProviderName | None,
    run_id: str,
    *,
    attempt_id: str,
    config: CloudConfig,
    images: ImageManifest,
    root: Path,
    stop_after_checkpoint: int | None = None,
) -> ResolvedJob:
    """Pure configuration step. Reads the job, its training config and nothing else."""
    raw = yaml.safe_load(path.read_text("utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} does not contain a job mapping")
    if "gpu" not in raw and "cpu" not in raw:
        raw["gpu"] = config.gpu_class
    spec = JobSpec.model_validate(raw)
    secrets = list(spec.secrets)
    if spec.kind == "serve" and SERVE_API_KEY not in secrets:
        secrets.append(SERVE_API_KEY)
    image = images.get(spec.image)
    fields = _training_fields(spec, root)
    return ResolvedJob(
        **{**spec.model_dump(), "secrets": sorted(secrets)},
        run_id=run_id,
        attempt_id=attempt_id,
        provider=provider_override or config.default_provider,
        image_ref=image.reference,
        image_qualified=image.qualified,
        code_sha=image.git_sha,
        lock_sha256=image.lock_sha256,
        checkpoint_repo=config.hub.checkpoints,
        data_repo=config.hub.data,
        training_fields=fields,
        training_identity=sha256(fields),
        stop_after_checkpoint=stop_after_checkpoint,
    )


def require_same_training(saved: Mapping[str, Any], requested: Mapping[str, Any]) -> None:
    changed = {
        key: (saved.get(key, "<absent>"), requested.get(key, "<absent>"))
        for key in sorted(saved.keys() | requested.keys())
        if saved.get(key, "<absent>") != requested.get(key, "<absent>")
    }
    if changed:
        raise ResumeMismatchError(changed)


def job_ceiling(job: JobSpec, config: CloudConfig) -> int:
    """The lower of the job's own limit and the configured ceiling."""
    ceiling = micro_usd(config.budget.max_cost_per_job_usd)
    return ceiling if job.max_cost_usd is None else min(ceiling, micro_usd(job.max_cost_usd))


def plan_submission(
    job: ResolvedJob,
    rate: Rate | None,
    budget: BudgetView,
    *,
    now: datetime,
    reserve_seconds: int = UPLOAD_SECONDS + MARGIN_SECONDS,
) -> SubmissionPlan:
    """Choose the earliest limit, subtract the shutdown reserve and price the segment."""
    if rate is None:
        raise LaunchRefusedError(f"no price is known for {job.provider}; refusing to launch")
    limits = {
        "max_hours": int(job.max_hours * HOUR),
        "segment_limit": SEGMENT_SECONDS,
    }
    if rate.total > 0:
        balances = {
            "job_balance": budget.job_ceiling - budget.run_spend,
            "monthly_balance": budget.monthly_remaining,
        }
        for name, balance in balances.items():
            if balance <= 0:
                raise LaunchRefusedError(f"{name} is exhausted ({format_usd(balance)} left)")
            limits[name] = affordable_seconds(balance, rate.total)
    elif job.provider != "local":
        raise LaunchRefusedError(f"the price for {job.provider} is zero; refusing to launch")
    limited_by = min(limits, key=lambda name: limits[name])
    limit = limits[limited_by]
    work = limit - reserve_seconds
    if work <= 0:
        raise LaunchRefusedError(
            f"{limited_by} allows {limit}s, which does not cover the {reserve_seconds}s "
            "needed to save and shut down"
        )
    return SubmissionPlan(job, rate, limit, work, charge(rate.total, limit), limited_by, now)
