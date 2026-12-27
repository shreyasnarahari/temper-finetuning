"""Variables and the sanitized job document handed to every container."""

import json
from typing import Any

from .resolve import SubmissionPlan


def _seed(fields: dict[str, Any]) -> Any:
    return fields.get("config.seed")


def _data_hash(fields: dict[str, Any]) -> Any:
    for key in (
        "config.data.order_sha256",
        "config.data.ids_sha256",
        "config.dataset_sha256",
        "config.prompts.dataset_sha256",
    ):
        if fields.get(key):
            return fields[key]
    return None


def job_document(plan: SubmissionPlan) -> dict[str, Any]:
    """What the entrypoint needs. Holds secret names only."""
    job = plan.job
    return {
        "name": job.name,
        "kind": job.kind,
        "command": list(job.command),
        "run_id": job.run_id,
        "attempt_id": job.attempt_id,
        "provider": job.provider,
        "gpu": job.gpu,
        "cpu": job.cpu.model_dump() if job.cpu else None,
        "requires_fp8": job.uses_fp8,
        "secrets": list(job.secrets),
        "cache_dir": job.cache_dir,
        "port": job.port,
        "idle_seconds": job.idle_minutes * 60 if job.kind == "serve" else None,
        "image_ref": job.image_ref,
        "code_sha": job.code_sha,
        "lock_sha256": job.lock_sha256,
        "training_identity": job.training_identity,
        "seed": _seed(job.training_fields),
        "data_hash": _data_hash(job.training_fields),
        "work_seconds": plan.work_seconds,
        "limit_seconds": plan.limit_seconds,
        "limited_by": plan.limited_by,
        "rate_micro_usd_per_hour": plan.rate.total,
        "submitted_at": plan.submitted_at.isoformat(),
        "stop_at": plan.stop_at.isoformat(),
    }


def container_environment(plan: SubmissionPlan) -> dict[str, str]:
    job = plan.job
    values = {
        **job.env,
        "HF_HOME": f"{job.cache_dir}/hf",
        "TEMPER_RUN_ID": job.run_id,
        "TEMPER_ATTEMPT_ID": job.attempt_id,
        "TEMPER_PROVIDER": job.provider,
        "TEMPER_JOB_SPEC": json.dumps(job_document(plan), sort_keys=True),
    }
    if job.checkpoint_repo:
        values["TEMPER_CKPT_REPO"] = job.checkpoint_repo
    if job.data_repo:
        values["TEMPER_DATA_REPO"] = job.data_repo
    if job.stop_after_checkpoint is not None:
        values["TEMPER_STOP_AFTER_CHECKPOINT"] = str(job.stop_after_checkpoint)
    return dict(sorted(values.items()))


def served_model(command: list[str]) -> str:
    """The model ID an OpenAI-compatible server will list for this command."""

    def option(name: str) -> str | None:
        for index, argument in enumerate(command):
            if argument == name and index + 1 < len(command):
                return command[index + 1]
            if argument.startswith(f"{name}="):
                return argument.split("=", 1)[1]
        return None

    named = option("--served-model-name") or option("--model")
    if named:
        return named
    if "serve" in command and command.index("serve") + 1 < len(command):
        positional = command[command.index("serve") + 1]
        if not positional.startswith("-"):
            return positional
    raise ValueError("the serve command names no model; add --served-model-name")
