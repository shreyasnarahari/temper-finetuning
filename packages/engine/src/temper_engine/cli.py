"""Command line for the data engine. The graph itself arrives with M2."""

import typer

app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="Generate and verify agent trajectories.",
)

NOT_IMPLEMENTED_EXIT = 64


@app.callback()
def main() -> None:
    """Generate and verify agent trajectories."""


@app.command()
def run(
    resume: bool = typer.Option(False, "--resume", help="Continue from the last snapshot."),
) -> None:
    """Planned for M2: run the generation graph against a teacher endpoint."""
    typer.echo("temper-engine run is planned for M2 and is not implemented", err=True)
    raise typer.Exit(NOT_IMPLEMENTED_EXIT)
