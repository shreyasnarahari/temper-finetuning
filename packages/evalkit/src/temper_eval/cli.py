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
    resume: bool = typer.Option(False, "--resume", help="Continue an existing result file."),
) -> None:
    """Score the model behind TEMPER_LLM_BASE_URL."""
    progress, _ = _score(
        matrix, config, store, run_id, concurrency, limit, resume, suites=tuple(suites.split(","))
    )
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
        matrix, config, store, run_id, concurrency, None, resume, wanted=pilot(per_template)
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
    from .suites import load

    root, suite = Path.cwd(), load(config)
    model = next((row for row in load_matrix(matrix) if row.run_id == run_id), None)
    if model is None:
        raise typer.BadParameter(f"{run_id} is not in {matrix}")
    path = store_path(store, model, suite, "pilot" if "wanted" in scope else "")
    if path.exists() and not resume:
        raise typer.BadParameter(f"{path} exists; pass --resume to continue it")
    results = ResultStore(path, model.identity(suite))

    async def play():
        async with ChatEndpoint.from_environment(concurrency=concurrency) as endpoint:
            if endpoint.model != run_id:
                raise EndpointError(f"the endpoint serves {endpoint.model}, not {run_id}")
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
    """Print scorecards. Refuses when any attempt is missing."""
    from .metrics import IncompleteResultsError
    from .report import collect, markdown
    from .runner import load_matrix
    from .suites import load

    suite = load(config)
    runs = [row for row in load_matrix(matrix) if row.stage == stage]
    try:
        cards = collect(runs, suite, Path.cwd(), store)
    except IncompleteResultsError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from None
    typer.echo(markdown(cards, suite))
    if output:
        output.write_text(json.dumps(cards, indent=2) + "\n", "utf-8")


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
    from .suites import load

    suite = load(config)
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
