"""Glue between plans, the ledger and providers."""

import os
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from .config import CloudConfig
from .ledger import TERMINAL, Ledger
from .money import charge, micro_usd
from .prices import LOCAL, Rate
from .providers import modal_spec, runpod
from .providers.base import (
    BaseProvider,
    NotReadyError,
    ProviderError,
    StopFailedError,
    UnknownSubmissionError,
)
from .redact import Redactor
from .resolve import SERVE_API_KEY, LaunchRefusedError, SubmissionPlan
from .spec import Endpoint, JobSpec

_CREDENTIALS = (
    "RUNPOD_API_KEY",
    "HF_TOKEN",
    "WANDB_API_KEY",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    SERVE_API_KEY,
)


def _redacted(error: Exception) -> str:
    return Redactor.from_environment(os.environ, _CREDENTIALS).text(str(error))


def rate_for(job: JobSpec, provider: str, config: CloudConfig) -> Rate:
    if provider == "local":
        return LOCAL
    if provider == "modal":
        return modal_spec.rate(job, config.modal)
    return runpod.rate(job)


def require_launchable(plan: SubmissionPlan) -> None:
    """Conditions that matter only for a real allocation. A dry run shows them instead."""
    job = plan.job
    if job.provider == "local":
        return
    if not job.image_qualified:
        raise LaunchRefusedError(
            f"the {job.image} image has no qualified digest; build and push it, "
            "then record it in configs/images.json"
        )
    if not job.checkpoint_repo:
        raise LaunchRefusedError("hub.checkpoints is not set in configs/cloud.yaml")


def _submit(ledger: Ledger, plan: SubmissionPlan, cap: int, call: Callable[[], Any]) -> Any:
    attempt = plan.job.attempt_id
    require_launchable(plan)
    ledger.reserve(plan, cap)
    try:
        return call()
    except ProviderError as error:
        if not ledger.find(attempt)["handle"]:  # with a handle, something was allocated
            ledger.update(attempt, state="failed", settled=0, detail={"error": _redacted(error)})
        raise
    except UnknownSubmissionError as error:
        # Something may be running. Keep the reservation until someone has looked.
        ledger.update(attempt, state="unknown", detail={"error": _redacted(error)})
        raise


def launch(provider: BaseProvider, plan: SubmissionPlan, ledger: Ledger, cap: int) -> str:
    handle = _submit(ledger, plan, cap, lambda: provider.submit(plan))
    ledger.place(plan.job.attempt_id, handle)
    return handle


def serve(
    provider: BaseProvider, plan: SubmissionPlan, ledger: Ledger, cap: int, api_key: str | None
) -> Endpoint:
    attempt = plan.job.attempt_id

    def record(handle: str) -> None:
        ledger.place(attempt, handle)

    try:
        endpoint = _submit(
            ledger, plan, cap, lambda: provider.serve(plan, api_key=api_key, on_handle=record)
        )
    except (NotReadyError, ProviderError, StopFailedError) as error:
        _settle_failed_endpoint(provider, ledger, attempt, error)
        raise
    ledger.update(attempt, state="running")
    return endpoint


def _settle_failed_endpoint(
    provider: BaseProvider, ledger: Ledger, attempt: str, error: Exception
) -> None:
    """Only the provider knows whether an allocated endpoint has ended. Without its word, the
    reservation stays."""
    row = ledger.find(attempt)
    if not row["handle"]:
        return
    try:
        refresh(provider, ledger, row)
    except ProviderError as lookup:
        detail = {"error": _redacted(error), "lookup": _redacted(lookup)}
        ledger.update(attempt, state="unknown", detail=detail)


def refresh(
    provider: BaseProvider, ledger: Ledger, row: dict[str, Any], now: datetime | None = None
) -> dict[str, Any]:
    """Update one attempt from the provider and settle its cost once it has ended."""
    if row["state"] in TERMINAL or not row["handle"]:
        return row
    status = provider.describe(row["handle"])
    settled = None
    if status.state in TERMINAL:
        settled = _settle(provider, row, status.detail, now or datetime.now(UTC))
    ledger.update(row["attempt_id"], state=status.state, settled=settled, detail=status.detail)
    return ledger.find(row["attempt_id"])


def _settle(
    provider: BaseProvider, row: dict[str, Any], detail: dict[str, Any], now: datetime
) -> int:
    """Prefer billed cost, then measured time, then the wall clock as an upper bound."""
    billed = getattr(provider, "billed", None)
    if billed is not None and (actual := billed(row["handle"])) is not None:
        return actual[0]
    elapsed = detail.get("elapsed_seconds")
    if elapsed is None:
        end = min(now, datetime.fromisoformat(row["stop_at"]))
        elapsed = max(0.0, (end - datetime.fromisoformat(row["created_at"])).total_seconds())
    return min(row["reserved"], charge(row["rate_per_hour"], elapsed))


def monthly_cap(config: CloudConfig) -> int:
    return micro_usd(config.budget.monthly_cap_usd)
