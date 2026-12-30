"""Command line for the data engine.

Exit codes of `run`: 0 the campaign is complete, 3 an audit is waiting for a person, 4 paused with
work left, 5 stopped by a rule before the quotas were full, 2 refused.
"""

import asyncio
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import typer

app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="Generate, audit and freeze verified agent trajectories.",
)
CONFIG = Path("configs/engine/v0.1.yaml")
ConfigOption = typer.Option(CONFIG, "--config", help="Campaign file.")
StoreOption = typer.Option(None, "--store", help="Base directory on a local disk.")
EXIT_CODES = {"complete": 0, "audit_pending": 3, "paused": 4}


@app.callback()
def main() -> None:
    """Generate, audit and freeze verified agent trajectories."""


def _refuse(error: object) -> typer.Exit:
    typer.echo(f"error: {error}", err=True)
    return typer.Exit(2)


def _print(value: Any) -> None:
    typer.echo(json.dumps(value, indent=2, ensure_ascii=False))


def _remote(branch: str) -> Any:
    """Private storage from the environment, or None. A public repository is refused."""
    from .remote import HubStore, LocalStore

    if local := os.environ.get("TEMPER_STORE_DIR"):
        return LocalStore(Path(local), branch.replace("/", "-"))
    if repo := os.environ.get("TEMPER_DATA_REPO"):
        store = HubStore(repo, branch, repo_type="dataset")
        store.require_private()
        return store
    return None


def _needed(branch: str) -> Any:
    store = _remote(branch)
    if store is None:
        raise _refuse("set TEMPER_DATA_REPO to the private dataset repository")
    return store


def _open(config: Path, store: Path | None) -> tuple[Any, Path]:
    from .config import load_campaign, store_directory

    campaign = load_campaign(config)
    return campaign, store_directory(campaign, store)


def _offline(config: Path, store: Path | None, work: Any) -> Any:
    """Run a function on an existing ledger without contacting a teacher."""
    from .campaign import evaluation_for
    from .config import ConfigError
    from .engine import Engine
    from .overlap import EvaluationMismatchError
    from .scripted import ScriptedSampler
    from .store import LEDGER_FILE, Ledger, LedgerError, single_writer

    try:
        campaign, directory = _open(config, store)
        if not (directory / LEDGER_FILE).exists():
            raise ConfigError(f"{directory} holds no campaign yet")
        # Reading old results stays possible while the evaluation suite is being changed.
        open_suite = campaign.model_copy(update={"require_frozen_evaluation": False})
        evaluation = evaluation_for(open_suite, Path.cwd())
        with single_writer(directory):
            ledger = Ledger(
                directory / LEDGER_FILE, campaign.campaign, campaign.identity(evaluation)
            )
            try:
                return work(Engine(campaign, ledger, evaluation, ScriptedSampler()), directory)
            finally:
                ledger.close()
    except (ConfigError, EvaluationMismatchError, LedgerError) as error:
        raise _refuse(error) from None


@app.command()
def run(
    config: Path = ConfigOption,
    store: Path | None = StoreOption,
    resume: bool = typer.Option(False, "--resume", help="Continue an existing campaign."),
    max_batches: int | None = typer.Option(None, min=1, help="Pause after this many batches."),
) -> None:
    """Propose, sample and judge until the quotas are full or a person is needed."""
    from pydantic import ValidationError
    from temper_sandbox.core.errors import PolicyTransportError

    from .campaign import open_campaign, stop_on_signals, write_sheet
    from .config import ConfigError
    from .llm import EndpointError
    from .overlap import EvaluationMismatchError
    from .store import LEDGER_FILE, LedgerError

    async def go() -> tuple[Any, list[str]]:
        campaign, directory = _open(config, store)
        if (directory / LEDGER_FILE).exists() and not resume:
            raise ConfigError(f"{directory} holds a campaign; pass --resume to continue it")
        remote = _remote(f"campaign/{campaign.campaign}")
        if remote is None and campaign.teacher.kind == "served":
            typer.echo("warning: no TEMPER_DATA_REPO, so there are no remote snapshots", err=True)
        async with open_campaign(campaign, directory, Path.cwd(), remote=remote) as active:
            stop_on_signals(active)
            outcome = await active.run(max_batches)
            files: list[str] = []
            if outcome.status == "audit_pending":
                audit = active.engine.ledger.audit(outcome.detail["audit_id"])
                files = [str(p) for p in write_sheet(active.engine.ledger, audit, directory)]
            return outcome, files

    try:
        outcome, files = asyncio.run(go())
    except (
        ConfigError,
        EndpointError,
        EvaluationMismatchError,
        LedgerError,
        PolicyTransportError,
        ValidationError,
    ) as error:
        raise _refuse(error) from None
    _print({"status": outcome.status, "batches": outcome.batches, **outcome.detail})
    if files:
        typer.echo(f"Read {files[0]}, fill in {files[1]} and pass it to temper-engine decide.")
    raise typer.Exit(EXIT_CODES.get(outcome.status, 5))


@app.command()
def status(config: Path = ConfigOption, store: Path | None = StoreOption) -> None:
    """Totals, quotas, yields and throughput from the ledger."""
    from .campaign import shortfall, throughput

    def work(engine: Any, directory: Path) -> None:
        ledger = engine.ledger
        yields = {
            role: {
                template: {"passed": passed, "scored": scored}
                for template, (passed, scored) in ledger.yields(teacher.model_id).items()
            }
            for role, teacher in engine.config.teachers().items()
        }
        _print(
            {
                "directory": str(directory),
                "campaign_digest": ledger.digest,
                "batches": ledger.commits(),
                **shortfall(engine),
                "usage": ledger.usage(),
                "requests": throughput(ledger),
                "yields": yields,
            }
        )

    _offline(config, store, work)


def _form(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text("utf-8"))
    except ValueError as error:
        raise _refuse(f"{path} is not JSON: {error}") from None
    if not isinstance(value, dict):
        raise _refuse(f"{path} is not a decision form")
    return value


@app.command()
def decide(
    form: Path = typer.Argument(..., help="A filled-in form from the audits directory."),
    config: Path = ConfigOption,
    store: Path | None = StoreOption,
) -> None:
    """Record a reviewer's decision about one block. `run --resume` then continues."""
    from .campaign import DecisionError, record_decision

    value = _form(form)

    def work(engine: Any, directory: Path) -> bool:
        try:
            return record_decision(engine.ledger, value)
        except DecisionError as error:
            raise _refuse(error) from None

    new = _offline(config, store, work)
    typer.echo("recorded" if new else "already recorded, nothing changed")


@app.command("audit-final")
def audit_final(
    form: Path | None = typer.Option(None, help="The filled-in form."),
    config: Path = ConfigOption,
    store: Path | None = StoreOption,
) -> None:
    """Draw the fixed sample of the final population, or record its result."""
    from .campaign import DecisionError, checked_decision, write_sheet
    from .release import audit_result, publication_audit

    value = _form(form) if form else None

    def work(engine: Any, directory: Path) -> None:
        if value is None and not engine.population().complete:
            raise _refuse("the campaign is not complete yet")
        audit = publication_audit(engine.ledger, engine.config.seed)
        if value is None:
            page, blank = write_sheet(engine.ledger, audit, directory)
            typer.echo(f"Read {page}, fill in {blank} and pass it with --form.")
            return
        try:
            engine.ledger.finish_publication(audit, checked_decision(audit, value))
        except DecisionError as error:
            raise _refuse(error) from None
        _print(audit_result(engine.ledger))

    _offline(config, store, work)


@app.command()
def snapshot(config: Path = ConfigOption, store: Path | None = StoreOption) -> None:
    """Upload both databases now."""
    from .snapshots import push

    def work(engine: Any, directory: Path) -> None:
        name = engine.config.campaign
        _print(push(directory, _needed(f"campaign/{name}"), engine.ledger.digest))

    _offline(config, store, work)


@app.command()
def restore(config: Path = ConfigOption, store: Path | None = StoreOption) -> None:
    """Put the newest valid snapshot into an empty campaign directory."""
    from .campaign import evaluation_for
    from .snapshots import SnapshotError
    from .snapshots import restore as fetch
    from .store import LedgerError

    campaign, directory = _open(config, store)
    open_suite = campaign.model_copy(update={"require_frozen_evaluation": False})
    digest = campaign.digest(evaluation_for(open_suite, Path.cwd()))
    try:
        _print(fetch(_needed(f"campaign/{campaign.campaign}"), directory, digest))
    except (SnapshotError, LedgerError) as error:
        raise _refuse(error) from None


@app.command("import-data")
def import_data(
    raw: Path = typer.Option(..., help="Directory with the pinned downloads."),
    config: Path = typer.Option(Path("configs/data/imports-v2.yaml"), "--config"),
    out: Path = typer.Option(Path("data/imports-v2"), help="A new, empty directory."),
    processes: int = typer.Option(4, min=1),
) -> None:
    """Convert, screen and sample the public datasets."""
    from .importers.pools import build_imports, load_imports

    manifest = build_imports(load_imports(config), raw, out, Path.cwd(), processes)
    _print({name: report["stages"] for name, report in manifest["pools"].items()})


def _commit() -> str:
    """The commit of this checkout, marked if files differ from it."""

    def git(*arguments: str) -> str:
        result = subprocess.run(["git", *arguments], capture_output=True, text=True, check=True)
        return result.stdout.strip()

    return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")


@app.command()
def release(
    config: Path = ConfigOption,
    store: Path | None = StoreOption,
    imports: Path = typer.Option(Path("data/imports-v2"), help="Imported pools to include."),
    out: Path | None = typer.Option(None, help="Defaults to data/<version>."),
    publish: bool = typer.Option(False, help="Upload, validate the download and tag it."),
) -> None:
    """Freeze the accepted rows as a dataset version."""
    from .release import ReleaseError, build_release, is_sealed, seal

    def work(engine: Any, directory: Path) -> None:
        target = out or Path("data") / engine.config.version
        try:
            if not is_sealed(target):
                build_release(engine, target, commit=_commit(), imports=imports)
            if publish:
                branch = f"staging/{engine.config.version}"
                _print(seal(target, _needed(branch), engine.evaluation))
        except ReleaseError as error:
            raise _refuse(error) from None
        typer.echo(f"{target / 'manifest.json'}")

    _offline(config, store, work)


@app.command()
def validate(
    version: str = typer.Option("v0.1", help="A directory below data/."),
    root: Path = typer.Option(Path("data"), help="Where the versions are."),
    evaluation: Path = typer.Option(Path("configs/eval/suites.yaml")),
) -> None:
    """Check a version, or a set of imports, from its files alone."""
    from temper_sandbox.core.identity import sandbox_hash

    from .dataset import MANIFEST, read_manifest
    from .importers.pools import import_problems
    from .overlap import load_evaluation
    from .release import validate_release

    target = root / version
    if not (target / MANIFEST).exists():
        raise _refuse(f"{target / MANIFEST} does not exist")
    index = load_evaluation(Path.cwd(), evaluation, sandbox_hash())
    manifest = read_manifest(target)
    imported = "pools" in manifest
    found = (
        import_problems(target, manifest, index) if imported else validate_release(target, index)
    )
    for problem in found:
        typer.echo(problem, err=True)
    if found:
        raise typer.Exit(1)
    rows = sum(entry["rows"] for entry in manifest["files"])
    state = "imports" if imported else manifest["status"]
    typer.echo(f"{version} is valid ({state}): {rows} rows in {len(manifest['files'])} files")


@app.command("eligibility")
def eligibility_report(
    imports: Path = typer.Option(Path("data/imports-v2"), help="Imported pools."),
    version: Path = typer.Option(Path("data/v0.1"), help="A frozen version, if there is one."),
    out: Path = typer.Option(Path("docs/results/m2"), help="Where the two reports go."),
) -> None:
    """Write the row accounting and the supply for M3, M4 and M5. Holds counts, no rows."""
    from .dataset import MANIFEST, read_manifest
    from .release import eligibility

    manifest = read_manifest(imports)
    frozen = read_manifest(version) if (version / MANIFEST).exists() else None
    rows = frozen["coverage"]["rows"] if frozen and frozen["status"] == "sealed" else 0
    supply = {"imports": manifest["version"], **eligibility(rows, manifest)}
    accounting = {key: value for key, value in manifest.items() if key != "files"}
    out.mkdir(parents=True, exist_ok=True)
    for name, value in (("eligibility", supply), ("imports", accounting)):
        text = json.dumps(value, indent=2, ensure_ascii=False)
        (out / f"{name}.json").write_text(text + "\n", "utf-8")
    _print(supply["needs"])
