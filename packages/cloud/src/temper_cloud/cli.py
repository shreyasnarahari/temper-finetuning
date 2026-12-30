"""temper-cloud: launch, watch, stop and price jobs on any provider."""

import csv
import json
import os
import secrets as randomness
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from .config import CloudConfig, ConfigError, ImageManifest, load_config, load_images
from .ledger import TERMINAL, AmbiguousReferenceError, Ledger, default_state_dir
from .money import format_usd
from .prices import UnknownRateError, require_fresh
from .providers.base import (
    BaseProvider,
    NotReadyError,
    ProviderError,
    StopFailedError,
    UnknownSubmissionError,
)
from .redact import Redactor
from .resolve import (
    SERVE_API_KEY,
    BudgetView,
    LaunchRefusedError,
    ResumeMismatchError,
    SubmissionPlan,
    job_ceiling,
    plan_submission,
    require_same_training,
    resolve_job,
)
from .spec import ProviderName

app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="Launch, watch, stop and price Temper jobs on any provider.",
)
CREDENTIALS = (
    "RUNPOD_API_KEY",
    "HF_TOKEN",
    "WANDB_API_KEY",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    SERVE_API_KEY,
)
EXPECTED = (
    AmbiguousReferenceError,
    ConfigError,
    FileNotFoundError,
    LaunchRefusedError,
    NotReadyError,
    ProviderError,
    ResumeMismatchError,
    StopFailedError,
    UnknownRateError,
    UnknownSubmissionError,
    ValidationError,
)


def _redacted(error: Exception) -> str:
    return Redactor.from_environment(os.environ, CREDENTIALS).text(str(error))


def _fail(error: Exception) -> typer.Exit:
    typer.echo(f"error: {_redacted(error)}", err=True)
    return typer.Exit(2)


def _root() -> Path:
    here = Path.cwd().resolve()
    for directory in (here, *here.parents):
        if (directory / "configs" / "cloud.yaml").is_file():
            return directory
    raise ConfigError("run this inside the Temper checkout; configs/cloud.yaml was not found")


def _load() -> tuple[Path, CloudConfig, ImageManifest]:
    root = _root()
    config = load_config(root / "configs" / "cloud.yaml")
    return root, config, load_images(config, root)


def _ledger() -> Ledger:
    return Ledger(default_state_dir() / "launches.sqlite")


def _provider(name: str, config: CloudConfig) -> BaseProvider:
    if name == "local":
        from .providers.local import LocalProvider

        return LocalProvider(default_state_dir())
    if name == "runpod":
        from .providers.runpod import RunPodProvider

        return RunPodProvider(config.runpod)
    from .providers.modal import ModalProvider

    return ModalProvider(config.modal)


def _plan(
    job: Path,
    provider: ProviderName | None,
    run_id: str | None,
    stop_after_checkpoint: int | None,
    ledger: Ledger | None,
) -> tuple[SubmissionPlan, CloudConfig]:
    from .launch import monthly_cap, rate_for

    root, config, images = _load()
    now = datetime.now(UTC).replace(microsecond=0)
    stamp = f"{now:%Y%m%d-%H%M%S}-{randomness.token_hex(2)}"
    resolved = resolve_job(
        job if job.is_absolute() or job.exists() else root / job,
        provider,
        run_id or f"{job.stem.replace('_', '-')}-{stamp}",
        attempt_id=f"a{stamp}",
        config=config,
        images=images,
        root=root,
        stop_after_checkpoint=stop_after_checkpoint,
    )
    spend, remaining = 0, monthly_cap(config)
    if ledger:
        spend = ledger.run_spend(resolved.run_id)
        remaining = ledger.monthly_remaining(monthly_cap(config), now)
        saved = ledger.saved_fields(resolved.run_id)
        if saved is not None:
            require_same_training(saved, resolved.training_fields)
    if resolved.provider != "local":
        require_fresh(now.date())
    rate = rate_for(resolved, resolved.provider, config)
    budget = BudgetView(job_ceiling(resolved, config), remaining, spend)
    return plan_submission(resolved, rate, budget, now=now), config


def _describe(plan: SubmissionPlan, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "provider": plan.job.provider,
        "run_id": plan.job.run_id,
        "attempt_id": plan.job.attempt_id,
        "training_identity": plan.job.training_identity,
        "hardware": plan.rate.hardware,
        "rate_per_hour": format_usd(plan.rate.total),
        "reserved": format_usd(plan.reserved),
        "limited_by": plan.limited_by,
        "limit_seconds": plan.limit_seconds,
        "work_seconds": plan.work_seconds,
        "image_qualified": plan.job.image_qualified,
        "payload": payload,
    }


def _warn_if_cut_short(plan: SubmissionPlan) -> None:
    """The limits in the job files are written for RunPod. Modal costs about twice as much."""
    wanted, granted = plan.job.max_hours, plan.limit_seconds / 3600
    if plan.limited_by != "max_hours":
        typer.echo(
            f"note: {plan.limited_by} ends this job after {granted:.2f} hours, "
            f"the job file asks for {wanted:g}",
            err=True,
        )


JobFile = typer.Argument(..., help="Job file, for example configs/jobs/smoke.yaml.")
ProviderFlag = typer.Option(None, "--provider", help="Overrides default_provider.")
RunId = typer.Option(None, "--run-id", help="Reuse a run ID to resume it.")
DryRun = typer.Option(False, "--dry-run", help="Print the sanitized request and stop.")
Reference = typer.Argument(..., help="Attempt ID, run ID or job name.")


def _dry_run(
    job: Path, provider: ProviderName | None, run_id: str | None, stop_after: int | None
) -> None:
    plan, config = _plan(job, provider, run_id, stop_after, None)
    payload = _provider(plan.job.provider, config).render(plan)
    _warn_if_cut_short(plan)
    typer.echo(json.dumps(_describe(plan, Redactor().data(payload)), indent=2, sort_keys=True))


@app.command()
def run(
    job: Path = JobFile,
    provider: ProviderName | None = ProviderFlag,
    run_id: str | None = RunId,
    dry_run: bool = DryRun,
    detach: bool = typer.Option(False, "--detach", help="Return once the job is submitted."),
    stop_after_checkpoint: int | None = typer.Option(
        None, help="Stop after this step is committed. The schedule keeps its full length."
    ),
) -> None:
    """Submit a batch job."""
    from .launch import launch, monthly_cap, refresh

    try:
        if dry_run:
            return _dry_run(job, provider, run_id, stop_after_checkpoint)
        ledger = _ledger()
        plan, config = _plan(job, provider, run_id, stop_after_checkpoint, ledger)
        if plan.job.kind != "batch":
            raise LaunchRefusedError("this is a serve job; use temper-cloud serve")
        _warn_if_cut_short(plan)
        adapter = _provider(plan.job.provider, config)
        handle = launch(adapter, plan, ledger, monthly_cap(config))
        attempt = plan.job.attempt_id
        typer.echo(json.dumps({"attempt_id": attempt, "handle": handle, "run_id": plan.job.run_id}))
        if detach:
            return
        redactor = Redactor.from_environment(os.environ, CREDENTIALS)
        clean = redactor.lines()
        try:
            adapter.watch(handle, lambda line: typer.echo(clean(line)))
        except KeyboardInterrupt:
            typer.echo(f"the job is still running; end it with: temper-cloud stop {attempt}")
            raise typer.Exit(130) from None
        row = refresh(adapter, ledger, ledger.find(attempt))
        detail = redactor.data(json.loads(row["detail"]))
        typer.echo(json.dumps({"state": row["state"], "detail": detail}))
    except EXPECTED as error:
        raise _fail(error) from None
    raise typer.Exit(0 if row["state"] in ("done", "stopped") else 1)


@app.command()
def serve(
    job: Path = JobFile,
    provider: ProviderName | None = ProviderFlag,
    run_id: str | None = RunId,
    dry_run: bool = DryRun,
) -> None:
    """Start an endpoint and print its address once the model answers."""
    from .launch import monthly_cap
    from .launch import serve as start

    try:
        if dry_run:
            return _dry_run(job, provider, run_id, None)
        ledger = _ledger()
        plan, config = _plan(job, provider, run_id, None, ledger)
        if plan.job.kind != "serve":
            raise LaunchRefusedError("this is a batch job; use temper-cloud run")
        _warn_if_cut_short(plan)
        key = os.environ.get(SERVE_API_KEY)
        if not key and plan.job.provider != "local":
            raise LaunchRefusedError(f"{SERVE_API_KEY} is not set; endpoints must be authenticated")
        adapter = _provider(plan.job.provider, config)
        endpoint = start(adapter, plan, ledger, monthly_cap(config), key)
    except EXPECTED as error:
        raise _fail(error) from None
    typer.echo(f"TEMPER_LLM_BASE_URL={endpoint.base_url}")
    typer.echo(f"TEMPER_LLM_MODEL={endpoint.model}")


def _lookup(ledger: Ledger, reference: str) -> dict[str, Any]:
    try:
        row = ledger.find(reference)
    except KeyError as error:
        raise ConfigError(str(error.args[0])) from error
    if not row["handle"]:
        raise ConfigError(f"attempt {row['attempt_id']} has no handle ({row['state']})")
    return row


@app.command()
def logs(
    reference: str = Reference,
    follow: bool = typer.Option(False, "--follow", "-f", help="Keep streaming new lines."),
) -> None:
    """Print a job's output."""
    clean = Redactor.from_environment(os.environ, CREDENTIALS).lines()
    try:
        row = _lookup(_ledger(), reference)
        for line in _provider(row["provider"], _load()[1]).logs(row["handle"], follow):
            typer.echo(clean(line))
    except EXPECTED as error:
        raise _fail(error) from None


@app.command()
def stop(reference: str = Reference) -> None:
    """Stop a job and confirm with the provider that it has ended."""
    from .launch import refresh

    try:
        ledger = _ledger()
        row = _lookup(ledger, reference)
        adapter = _provider(row["provider"], _load()[1])
        adapter.stop(row["handle"])
        row = refresh(adapter, ledger, row)
    except EXPECTED as error:
        raise _fail(error) from None
    typer.echo(json.dumps({"attempt_id": row["attempt_id"], "state": row["state"]}))


@app.command()
def cost(
    csv_path: Path | None = typer.Option(None, "--csv", help="Also write the rows here."),
    since: str | None = typer.Option(None, help="ISO date, for example 2026-12-26."),
    update: bool = typer.Option(False, "--update", help="Ask providers about open attempts first."),
) -> None:
    """Show reserved and settled cost per attempt."""
    from .launch import refresh

    failures = 0
    try:
        _, config, _ = _load()
        ledger = _ledger()
        rows = ledger.attempts(since)
    except EXPECTED as error:
        raise _fail(error) from None
    if update:
        for index, row in enumerate(rows):
            try:
                rows[index] = refresh(_provider(row["provider"], config), ledger, row)
            except EXPECTED as error:
                failures += 1
                message = f"{row['attempt_id']}: could not be updated: {_redacted(error)}"
                typer.echo(message, err=True)
    if csv_path:
        columns = [
            key for key in (rows[0] if rows else {}) if key not in ("training_fields", "detail")
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    table = Table("attempt", "run", "provider", "state", "reserved", "settled")
    for row in rows:
        settled = "-" if row["settled"] is None else format_usd(row["settled"])
        table.add_row(
            row["attempt_id"],
            row["run_id"],
            row["provider"],
            row["state"],
            format_usd(row["reserved"]),
            settled,
        )
    Console().print(table)
    total = sum(r["reserved"] if r["settled"] is None else r["settled"] for r in rows)
    typer.echo(f"committed: {format_usd(total)}")
    if failures:
        raise typer.Exit(1)


def _reconcile_row(
    adapter: BaseProvider, ledger: Ledger, row: dict[str, Any], now: datetime, stop_stale: bool
) -> bool:
    """Bring one open attempt up to date. True when it needs attention."""
    from .launch import refresh
    from .providers.modal import ModalProvider

    attempt = row["attempt_id"]
    if row["handle"]:
        row = refresh(adapter, ledger, row)
        overdue = now > datetime.fromisoformat(row["stop_at"])
        late = row["state"] not in TERMINAL and overdue
        if late and stop_stale:
            adapter.stop(row["handle"])
            row = refresh(adapter, ledger, row)
        typer.echo(f"{attempt}: {row['state']}{' (overdue)' if overdue else ''}")
        return late

    # A launch in another terminal has no handle until the provider answers. Looking for its job
    # now would stop a Modal deployment half way, or call a RunPod pod free that is being placed.
    settled_by = datetime.fromisoformat(row["created_at"]) + timedelta(
        seconds=adapter.submit_seconds
    )
    if now < settled_by and row["state"] == "submitting":
        typer.echo(f"{attempt}: still being submitted; left alone until {settled_by:%H:%M} UTC")
        return True
    found = adapter.find(attempt)
    if found:
        ledger.update(attempt, handle=found, state="unknown")
    elif isinstance(adapter, ModalProvider):
        if adapter.confirmed_stopped(attempt):
            detail = {"reason": "lost handle, confirmed stopped, charged reservation"}
            ledger.update(attempt, state="stopped", settled=row["reserved"], detail=detail)
            typer.echo(f"{attempt}: stopped, charged full reservation")
            return False
        ledger.update(attempt, state="unknown")
    elif now < settled_by:
        typer.echo(f"{attempt}: not listed yet; checked again after {settled_by:%H:%M} UTC")
        return True
    else:
        ledger.update(attempt, state="failed", settled=0)
    typer.echo(f"{attempt}: no handle recorded; provider has {found}")
    return True


@app.command()
def reconcile(
    stop_stale: bool = typer.Option(
        False, "--stop-stale", help="Stop attempts past their stop time."
    ),
    provider: ProviderName | None = typer.Option(
        None, "--provider", help="Also look here for jobs that the ledger does not know."
    ),
) -> None:
    """Compare the ledger with each provider. Run it daily while jobs are active.

    Exits with 1 when something needs attention. A job missing from the ledger is reported and never
    stopped, because another machine may have started it. An attempt that cannot be checked is
    reported too, and the others are still looked at.
    """
    try:
        _, config, _ = _load()
        ledger = _ledger()
        rows = ledger.attempts()
    except EXPECTED as error:
        raise _fail(error) from None
    problems, now = 0, datetime.now(UTC)
    known = {row["attempt_id"] for row in rows if row["state"] not in TERMINAL}
    names = {row["provider"] for row in rows} | ({provider} if provider else set())
    for name in sorted(names):
        try:
            live = _provider(name, config).live_attempts()
        except EXPECTED as error:
            typer.echo(f"{name}: its jobs could not be listed: {_redacted(error)}")
            problems += 1
            continue
        for attempt, handle in live.items():
            if attempt not in known:
                typer.echo(f"{attempt}: live on {name} as {handle}, but not in the ledger")
                problems += 1
    for row in rows:
        if row["state"] in TERMINAL:
            continue
        try:
            adapter = _provider(row["provider"], config)
            problems += _reconcile_row(adapter, ledger, row, now, stop_stale)
        except EXPECTED as error:
            typer.echo(f"{row['attempt_id']}: could not be checked: {_redacted(error)}")
            problems += 1
    raise typer.Exit(1 if problems else 0)


@app.command()
def doctor(provider: ProviderName | None = ProviderFlag) -> None:
    """Check credentials, images, repositories and hardware without allocating anything."""
    from . import doctor as checks

    try:
        _, config, images = _load()
        name = provider or config.default_provider
        if name == "local":
            results = checks.check_local(default_state_dir(), os.environ)
        else:
            results = [*checks.common(config, images), checks.hub_access(config)]
            if name == "runpod":
                results += checks.check_runpod(config, _provider(name, config))
            else:
                results += checks.check_modal(config)
    except EXPECTED as error:
        raise _fail(error) from None
    redactor = Redactor.from_environment(os.environ, CREDENTIALS)
    for check in results:
        typer.echo(
            f"{'ok  ' if check.passed else 'FAIL'} {check.name}: {redactor.text(check.detail)}"
        )
    raise typer.Exit(0 if all(check.passed for check in results) else 1)
