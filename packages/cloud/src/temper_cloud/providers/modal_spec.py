"""Translate a plan into Modal settings. Imports nothing from Modal, so snapshots stay cheap."""

import json
from typing import Any

from ..config import ModalSettings
from ..environment import container_environment, job_document
from ..prices import Rate, modal_rate
from ..resolve import SubmissionPlan
from ..spec import JobSpec

APP_PREFIX = "temper-"
START_SECONDS = 1800  # image pull and model load


def shape(job: JobSpec, settings: ModalSettings) -> tuple[str | None, int, int]:
    """GPU name, physical cores and GiB of memory."""
    if job.cpu is not None:
        return None, max(1, (job.cpu.vcpus + 1) // 2), job.cpu.ram_gb  # one core is two vCPUs
    return "L40S", settings.cores, settings.memory_gib


def rate(job: JobSpec, settings: ModalSettings) -> Rate:
    return modal_rate(*shape(job, settings))


def app_name(attempt_id: str) -> str:
    return f"{APP_PREFIX}{attempt_id}"


def render(plan: SubmissionPlan, settings: ModalSettings) -> dict[str, Any]:
    """The document that modal_app reads from TEMPER_JOB_SPEC before its decorators run."""
    job = plan.job
    gpu, cores, memory_gib = shape(job, settings)
    environment = container_environment(plan)
    environment.pop("TEMPER_JOB_SPEC")
    options: dict[str, Any] = {
        "gpu": gpu,
        # Request and limit are equal, so usage above the priced shape is impossible.
        "cpu": [cores, cores],
        "memory": [memory_gib * 1024, memory_gib * 1024],
        "timeout": plan.limit_seconds,
        "startup_timeout": START_SECONDS,
        "max_containers": 1,
    }
    if job.kind == "batch":
        options["retries"] = {"max_retries": 3, "initial_delay": 5.0, "backoff_coefficient": 2.0}
    else:
        options["scaledown_window"] = job.idle_minutes * 60
    return {
        **job_document(plan),
        "modal": {
            "app": app_name(job.attempt_id),
            "function": options,
            "volume": {"name": settings.volume, "path": job.cache_dir},
            "secret": {"name": settings.secret, "required_keys": list(job.secrets)},
            "registry_secret": settings.registry_secret,
            "environment": environment,
        },
    }


def encode(document: dict[str, Any]) -> str:
    return json.dumps(document, sort_keys=True, separators=(",", ":"))
