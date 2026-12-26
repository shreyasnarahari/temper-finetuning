"""Builders shared by the cloud tests."""

import json
from datetime import UTC, datetime
from pathlib import Path

from temper_cloud.config import CloudConfig, ImageManifest, ImageRecord
from temper_cloud.launch import rate_for
from temper_cloud.ledger import Ledger
from temper_cloud.resolve import (
    BudgetView,
    LaunchRefusedError,
    SubmissionPlan,
    plan_submission,
    resolve_job,
)

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
DOLLAR = 1_000_000

BATCH = {
    "name": "smoke-lora",
    "kind": "batch",
    "image": "train",
    "command": ["temper-train", "smoke", "--steps", "50", "--resume"],
    "gpu": "48gb-ada",
    "max_hours": 1,
    "max_cost_usd": 5,
}
SERVE = {
    "name": "teacher",
    "kind": "serve",
    "image": "serve",
    "command": ["vllm", "serve", "google/teacher", "--port", "8000"],
    "gpu": "48gb-ada",
    "max_hours": 2,
    "max_cost_usd": 10,
    "port": 8000,
}


def qualified(name: str) -> ImageRecord:
    return ImageRecord(
        repository=f"ghcr.io/example/temper-{name}",
        git_sha="c" * 40,
        digest="sha256:" + "d" * 64,
        lock_sha256="e" * 64,
    )


def config(**overrides) -> CloudConfig:
    values = {
        "default_provider": "runpod",
        "images": "configs/images.json",
        "hub": {"checkpoints": "example/temper-ckpt", "data": "example/temper-data"},
        "runpod": {"registry_id": "reg-1", "network_volume_id": "vol-1"},
    }
    return CloudConfig.model_validate({**values, **overrides})


IMAGES = ImageManifest(train=qualified("train"), serve=qualified("serve"))


def write_job(directory: Path, job: dict, name: str = "job.yaml") -> Path:
    path = directory / name
    path.write_text(json.dumps(job), "utf-8")  # JSON is valid YAML
    return path


def resolve(directory: Path, job: dict, provider="runpod", run_id="run-1", attempt="a1", **options):
    return resolve_job(
        write_job(directory, job),
        provider,
        run_id,
        attempt_id=attempt,
        config=options.pop("config", config()),
        images=options.pop("images", IMAGES),
        root=directory,
        **options,
    )


def make_plan(directory: Path, job: dict = BATCH, provider="runpod", **options) -> SubmissionPlan:
    now = options.pop("now", NOW)
    settings = options.get("config", config())
    resolved = resolve(directory, job, provider, **options)
    budget = BudgetView(job_ceiling=25 * DOLLAR, monthly_remaining=150 * DOLLAR)
    return plan_submission(resolved, rate_for(resolved, provider, settings), budget, now=now)


class FakeTime:
    """A clock that moves only when something sleeps."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def reserve_one(arguments) -> bool:
    """Importable by worker processes that compete for one balance."""
    path, submission, cap = arguments
    try:
        Ledger(path).reserve(submission, cap)
    except LaunchRefusedError:
        return False
    return True
