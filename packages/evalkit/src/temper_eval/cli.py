"""Command line for evaluation."""

import asyncio
import json
from pathlib import Path
from typing import Any

import typer

app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="Freeze task suites, score models and compare results.",
)
CONFIG = Path("configs/eval")
SuitesOption = typer.Option(CONFIG / "suites.yaml", "--config", help="Suite manifest.")
MatrixOption = typer.Option(CONFIG / "bases.yaml", "--matrix", help="Models to score.")
StoreOption = typer.Option(
    Path("outputs/eval"), "--store", envvar="TEMPER_EVAL_STORE", help="Keep this on a local disk."
)


@app.callback()
def main() -> None:
    """Freeze task suites, score models and compare results."""


@app.command("pin-external")
def pin_external(
    raw: Path = typer.Option(..., help="Directory with the downloaded files."),
) -> None:
    """Record digests, IDs and instructions of the public benchmarks."""
    from .external import write

    write(raw, CONFIG)
    typer.echo(f"wrote {CONFIG}/external.json and {CONFIG}/instruction_index.jsonl")


@app.command("build-suites")
def build_suites() -> None:
    """Select tasks and write a provisional suite."""
    from .suites import build

    root = Path.cwd()
    directory = root / CONFIG
    suite = build(
        root, directory, directory / "external.json", directory / "instruction_index.jsonl"
    )
    typer.echo(suite.suite_id)


def _suite(config: Path):
    """Load the suite only after its hashes, sandbox and golden solutions still match."""
    from .suites import load, validate

    problems = validate(Path.cwd(), config)
    for problem in problems:
        typer.echo(problem, err=True)
    if problems:
        raise typer.Exit(1)
    return load(config)


@app.command("validate-suites")
def validate_suites(config: Path = SuitesOption) -> None:
    """Rebuild and replay every frozen task."""
    from .suites import load, validate

    problems = validate(Path.cwd(), config)
    for problem in problems:
        typer.echo(problem, err=True)
    if problems:
        raise typer.Exit(1)
    suite = load(config)
    counts = ", ".join(f"{name} {entry.count}" for name, entry in suite.suites.items())
    typer.echo(f"{suite.suite_id} is valid ({suite.status}): {counts}")


@app.command()
def run(
    matrix: Path = MatrixOption,
    config: Path = SuitesOption,
    store: Path = StoreOption,
    run_id: str = typer.Option(..., "--run-id", help="Which row the endpoint is serving."),
    suites: str = typer.Option("test,heldout", help="Comma-separated suites."),
    concurrency: int = typer.Option(64, min=1),
    limit: int | None = typer.Option(None, min=1, help="Stop after this many attempts."),
    greedy_only: bool = typer.Option(
        False, "--greedy-only", help="One attempt per task, as the export matrix needs."
    ),
    resume: bool = typer.Option(False, "--resume", help="Continue an existing result file."),
) -> None:
    """Score the model behind TEMPER_LLM_BASE_URL."""
    from .runner import required

    names = tuple(suites.split(","))
    wanted = required(_suite(config), Path.cwd(), names, greedy_only)
    progress, _ = _score(matrix, config, store, run_id, concurrency, limit, resume, wanted=wanted)
    typer.echo(json.dumps(progress))
    raise typer.Exit(1 if progress["missing"] else 0)


@app.command()
def probe(
    matrix: Path = MatrixOption,
    config: Path = SuitesOption,
    store: Path = StoreOption,
    run_id: str = typer.Option(..., "--run-id", help="Which row the endpoint is serving."),
    per_template: int = typer.Option(1, min=1, help="Pilot tasks for each of the 120 templates."),
    concurrency: int = typer.Option(64, min=1),
    resume: bool = typer.Option(False, "--resume", help="Continue an existing result file."),
) -> None:
    """Measure difficulty on pilot seeds. Do this for every base before freezing the suites."""
    from .report import difficulty
    from .runner import pilot

    progress, results = _score(
        matrix,
        config,
        store,
        run_id,
        concurrency,
        None,
        resume,
        wanted=pilot(per_template),
        purpose="pilot",
    )
    typer.echo(json.dumps({**progress, **difficulty(results.rows())}, indent=2))
    raise typer.Exit(1 if progress["missing"] else 0)


def _score(
    matrix: Path,
    config: Path,
    store: Path,
    run_id: str,
    concurrency: int,
    limit: int | None,
    resume: bool,
    **scope: Any,
) -> tuple[dict[str, Any], Any]:
    """Score the endpoint's model on the given suites or pilot tasks."""
    from temper_engine.llm import ChatEndpoint, EndpointError

    from .results import ResultStore
    from .runner import describe, endpoint_policies, load_matrix, score, store_path
    from .servercheck import verify_weights

    root, suite = Path.cwd(), _suite(config)
    model = next((row for row in load_matrix(matrix) if row.run_id == run_id), None)
    if model is None:
        raise typer.BadParameter(f"{run_id} is not in {matrix}, or has no pinned revision yet")
    path = store_path(store, model, suite, scope.pop("purpose", ""))
    if path.exists() and not resume:
        raise typer.BadParameter(f"{path} exists; pass --resume to continue it")
    results = ResultStore(path, model.identity(suite))

    async def play():
        async with ChatEndpoint.from_environment(concurrency=concurrency) as endpoint:
            if endpoint.model != run_id:
                raise EndpointError(f"the endpoint serves {endpoint.model}, not {run_id}")
            await endpoint.verify(run_id)
            if model.stage == "export":
                await verify_weights(endpoint, f"{run_id}@{model.revision}")
            elif model.adapter:
                await verify_weights(endpoint, model.adapter)
            policies = endpoint_policies(endpoint, model.family)
            options = {"concurrency": concurrency, "limit": limit, **scope}
            return await score(model, suite, root, results, policies, **options)

    try:
        progress = asyncio.run(play())
    except* EndpointError as group:
        typer.echo(f"error: {group.exceptions[0]}", err=True)
        raise typer.Exit(2) from None
    return describe(model, progress), results


@app.command()
def report(
    stage: str = typer.Option("base", help="Only runs of this stage."),
    matrix: Path = MatrixOption,
    config: Path = SuitesOption,
    store: Path = StoreOption,
    output: Path | None = typer.Option(None, help="Also write the scorecards as JSON."),
) -> None:
    """Print scorecards. Refuses when any attempt is missing.

    `--stage release` writes the tables of docs/results/m7 instead, where a gap has its reason.
    """
    if stage == "release":
        return _release_report(config, store, output or Path("docs/results/m7"))
    from .metrics import IncompleteResultsError
    from .report import collect, markdown
    from .runner import load_matrix

    suite = _suite(config)
    runs = [row for row in load_matrix(matrix) if row.stage == stage]
    try:
        cards = collect(runs, suite, Path.cwd(), store)
    except IncompleteResultsError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from None
    typer.echo(markdown(cards, suite))
    if output:
        output.write_text(json.dumps(cards, indent=2) + "\n", "utf-8")


def _release_report(config: Path, store: Path, target: Path) -> None:
    from . import exports, stages

    root, suite = Path.cwd(), _suite(config)
    grid = exports.load_grid(CONFIG / "exports.yaml")
    runs = exports.staged_runs(grid, root)
    results = exports.read_results(runs, suite, store)
    lines, changed = exports.table(grid, suite, root, results, runs)
    verdicts = exports.decisions(lines)
    status = exports.target_status(verdicts)
    found = [
        stages.stage_line(row, suite, root, store, target / "external")
        for row in stages.load_stages(CONFIG / "stages.yaml")
    ]
    stages.write_csv(target / "stages.csv", found)
    stages.write_csv(target / "exports.csv", lines)
    document = {
        "suite_id": suite.suite_id,
        "suite_status": suite.status,
        "target": status,
        "decisions": verdicts,
        "changed_outcomes": changed,
    }
    (target / "tolerance.json").write_text(json.dumps(document, indent=2) + "\n", "utf-8")
    typer.echo(stages.stage_markdown(found))
    typer.echo(stages.export_markdown(lines, status))


@app.command("check-server")
def check_server(
    prompts: Path = typer.Option(..., help="configs/export/prompts/<model>.json"),
    output: Path | None = typer.Option(None, help="Also write the report here."),
) -> None:
    """Compare a server's prompts, stops and markers with training. Run it before every score."""
    from temper_engine.llm import ChatEndpoint, EndpointError

    from . import servercheck

    async def ask() -> dict[str, Any]:
        async with ChatEndpoint.from_environment() as endpoint:
            return await servercheck.check(endpoint, servercheck.load(prompts))

    try:
        report = asyncio.run(ask())
    except EndpointError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from None
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if output:
        output.write_text(text + "\n", "utf-8")
    typer.echo(text)
    raise typer.Exit(1 if report["problems"] else 0)


@app.command()
def compare(
    candidate: str = typer.Option(..., help="Run ID of the trained model."),
    base: str = typer.Option(..., help="Run ID of its own base."),
    matrix: Path = MatrixOption,
    base_matrix: Path = typer.Option(CONFIG / "bases.yaml", help="Where the base is listed."),
    config: Path = SuitesOption,
    store: Path = StoreOption,
    ifeval: Path | None = typer.Option(
        None, help='Strict accuracies as {"candidate": 0.8, "base": 0.81}.'
    ),
    output: Path = typer.Option(Path("docs/results/m4/comparisons.json")),
) -> None:
    """Paired differences of a trained model against its base, with the status of every gate."""
    from .metrics import IncompleteResultsError
    from .report import scorecard
    from .results import ResultStore
    from .runner import load_matrix, store_path
    from .selection import compare as compare_rows
    from .selection import comparison_table
    from .stats import PairingError

    suite = _suite(config)
    runs = {run.run_id: run for path in (base_matrix, matrix) for run in load_matrix(path)}
    try:
        rows = []
        for name in (candidate, base):
            if name not in runs:
                raise IncompleteResultsError(f"{name} is in no matrix")
            path = store_path(store, runs[name], suite)
            if not path.exists():
                raise IncompleteResultsError(f"{name} has no results for {suite.suite_id}")
            found = ResultStore(path, runs[name].identity(suite)).rows()
            scorecard(runs[name], suite, Path.cwd(), found)  # refuses missing attempts
            rows.append(found)
        shares = json.loads(ifeval.read_text("utf-8")) if ifeval else None
        result = compare_rows(rows[0], rows[1], shares)
    except (IncompleteResultsError, PairingError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from None
    document = json.loads(output.read_text("utf-8")) if output.exists() else {}
    document[candidate] = {"base": base, "suite_id": suite.suite_id, **result}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", "utf-8")
    typer.echo(comparison_table({candidate: result}))


@app.command(
    "serve-adapter", context_settings={"allow_extra_args": True, "ignore_unknown_options": True}
)
def serve_adapter(
    context: typer.Context,
    config: Path = typer.Option(..., "--config", help="Training config that pins the parent."),
    name: str = typer.Option(..., "--served-model-name", help="Name of the adapter."),
    target: Path = typer.Option(Path("/tmp/temper-adapters"), help="Where to put its files."),
) -> None:
    """Fetch the pinned adapter and hand over to the vLLM command after `--`."""
    import os

    from temper_engine.remote import StoreError

    from . import serving

    try:
        parent, rank = serving.read_pins(config)
        directory = serving.fetch(parent, serving.open_run(parent["run"]), target)
        server = serving.command(context.args, name, directory, rank)
    except (serving.ServingError, StoreError, OSError, KeyError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from None
    # The server takes over this process, so signals and exit codes reach it directly.
    os.execvp(server[0], server)


@app.command()
def decide(
    stage: str = typer.Option(..., help="dpo or grpo."),
    candidate: str = typer.Option(..., help="Run ID of the selected checkpoint."),
    parent: str = typer.Option(..., help="Run ID of its SFT parent."),
    matrix: Path = typer.Option(CONFIG / "exports.yaml", help="Candidate matrix."),
    parent_matrix: Path | None = typer.Option(
        None, help="Parent matrix, defaults to the candidate matrix or trained.yaml."
    ),
    config: Path = SuitesOption,
    store: Path = StoreOption,
    dev: Path = typer.Option(..., help="JSON list with the dev score of every checkpoint."),
    stopped: str = typer.Option(..., help="Why the run ended where it did."),
    gpu_hours: float = typer.Option(..., min=0),
    usd: float = typer.Option(..., min=0),
    output: Path | None = typer.Option(None, help="Defaults to docs/results/m5 or m6."),
) -> None:
    """Write decision.json: the selected checkpoint against its parent, gate by gate."""
    from .decision import GATES, stage_checkpoint
    from .decision import decide as decide_stage
    from .metrics import IncompleteResultsError
    from .report import scorecard
    from .results import ResultStore
    from .runner import load_matrix, store_path
    from .selection import DevScore
    from .stats import PairingError

    if stage not in GATES:
        raise typer.BadParameter("only dpo and grpo are decided here")
    suite = _suite(config)
    try:
        runs = {run.run_id: run for run in load_matrix(matrix)}
        if parent_matrix is None and parent not in runs:
            parent_matrix = CONFIG / "trained.yaml"
        parents = {r.run_id: r for r in load_matrix(parent_matrix)} if parent_matrix else runs
        if candidate not in runs:
            raise IncompleteResultsError(f"{candidate} is not in {matrix}")
        if parent not in parents:
            raise IncompleteResultsError(f"{parent} is not in {parent_matrix or matrix}")
        checkpoint = stage_checkpoint(stage, runs[candidate], parents[parent])
        found = []
        for run in (runs[candidate], parents[parent]):
            name = run.run_id
            path = store_path(store, run, suite)
            if not path.exists():
                raise IncompleteResultsError(f"{name} has no results for {suite.suite_id}")
            rows = ResultStore(path, run.identity(suite)).rows()
            scorecard(run, suite, Path.cwd(), rows)  # refuses missing attempts
            found.append(rows)
        scores = [DevScore.model_validate(row) for row in json.loads(dev.read_text("utf-8"))]
        result = decide_stage(
            stage,  # type: ignore[arg-type]
            parent_run=parent,
            candidate_run=candidate,
            dev_scores=scores,
            candidate=found[0],
            parent=found[1],
            stopped_because=stopped,
            costs={"gpu_hours": gpu_hours, "usd": usd},
            candidate_revision=checkpoint.revision,
            candidate_model_id=runs[candidate].model_id,
            checkpoint_run=checkpoint.run,
            checkpoint_step=checkpoint.step,
        )
    except (IncompleteResultsError, PairingError, ValueError, FileNotFoundError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from None
    output = output or Path("docs/results") / {"dpo": "m5", "grpo": "m6"}[stage] / "decision.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(result.model_dump_json(indent=2) + "\n", "utf-8")
    typer.echo(json.dumps({"status": result.status, "wrote": str(output)}))
