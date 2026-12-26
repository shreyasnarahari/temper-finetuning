"""Command line for evaluation. Task suites and adapters arrive with M1."""

import json
from pathlib import Path

import typer

from .metrics import paired_difference, success_rate

app = typer.Typer(
    no_args_is_help=True, pretty_exceptions_enable=False, help="Score verifier outcomes."
)

NOT_IMPLEMENTED_EXIT = 64


@app.callback()
def main() -> None:
    """Score verifier outcomes."""


@app.command()
def score(
    candidate: Path = typer.Argument(..., help="JSON array of booleans."),
    baseline: Path | None = typer.Option(None, help="JSON array for the same tasks."),
) -> None:
    """Score one outcome vector, optionally against a paired baseline."""
    outcomes = json.loads(candidate.read_text("utf-8"))
    result: dict[str, float | int] = {"n": len(outcomes), "success": success_rate(outcomes)}
    if baseline is not None:
        reference = json.loads(baseline.read_text("utf-8"))
        result["difference"] = paired_difference(outcomes, reference)
    typer.echo(json.dumps(result, sort_keys=True))


@app.command()
def run() -> None:
    """Planned for M1: run a frozen task suite against an endpoint."""
    typer.echo("temper-eval run is planned for M1 and is not implemented", err=True)
    raise typer.Exit(NOT_IMPLEMENTED_EXIT)
