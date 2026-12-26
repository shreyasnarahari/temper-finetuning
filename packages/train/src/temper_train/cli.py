"""Command line for training. Heavy imports stay inside the command that needs them."""

import json
from pathlib import Path

import typer

from . import exits

app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="Train Temper models with portable checkpoints.",
)


@app.callback()
def main() -> None:
    """Train Temper models with portable checkpoints."""


def _planned(name: str, milestone: str) -> None:
    typer.echo(f"temper-train {name} is planned for {milestone} and is not implemented", err=True)
    raise typer.Exit(exits.NOT_IMPLEMENTED)


@app.command()
def smoke(
    steps: int = typer.Option(50, min=1, help="Total optimizer updates in the schedule."),
    resume: bool = typer.Option(False, "--resume", help="Continue from the newest checkpoint."),
    stop_after_checkpoint: int | None = typer.Option(
        None,
        envvar="TEMPER_STOP_AFTER_CHECKPOINT",
        help="Stop once this step is committed. The schedule keeps its full length.",
    ),
    run_id: str = typer.Option(..., envvar="TEMPER_RUN_ID"),
    attempt_id: str = typer.Option(..., envvar="TEMPER_ATTEMPT_ID"),
    output_dir: Path = typer.Option(..., envvar="TEMPER_OUTPUT_DIR"),
    device: str = typer.Option("auto", help="cpu, cuda or auto."),
) -> None:
    """Run the deterministic LoRA fixture used to prove recovery."""
    import torch

    from .checkpoint import ConflictingCheckpointError, NoRecoveryPointError
    from .hub_ckpt import open_store
    from .identity import IncompatibleRunError
    from .smoke import SmokeConfig, StopFlag, run_smoke

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    stop = StopFlag()
    stop.install()
    config = SmokeConfig(steps=steps)
    if stop_after_checkpoint is not None and stop_after_checkpoint not in config.milestones:
        raise typer.BadParameter(f"checkpoints are committed at {config.milestones} and at the end")
    try:
        code = run_smoke(
            config,
            open_store(run_id),
            attempt_id=attempt_id,
            output_dir=output_dir,
            resume=resume,
            device=device,
            stop_after_checkpoint=stop_after_checkpoint,
            stop=stop,
        )
    except NoRecoveryPointError as error:
        typer.echo(f"no recovery point: {error}", err=True)
        raise typer.Exit(exits.NO_RECOVERY_POINT) from error
    except (IncompatibleRunError, ConflictingCheckpointError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(exits.INCOMPATIBLE) from error
    raise typer.Exit(code)


@app.command("compare-traces")
def compare_traces(
    reference: Path = typer.Argument(..., help="trace.jsonl from an uninterrupted run."),
    candidate: Path = typer.Argument(..., help="trace.jsonl from the recovery leg."),
    first: int = typer.Option(31),
    last: int = typer.Option(50),
    tolerance: float = typer.Option(1e-4),
) -> None:
    """Compare losses, inputs and learning rates over a range of updates."""
    from .trace import compare, read_trace

    result = compare(
        read_trace(reference), read_trace(candidate), first=first, last=last, tolerance=tolerance
    )
    typer.echo(json.dumps(result.as_dict(), indent=2, sort_keys=True))
    raise typer.Exit(0 if result.passed else 1)


@app.command()
def probe(output: Path | None = typer.Option(None, help="Also write the report here.")) -> None:
    """Check the installed training stack: tensors, adapter round trip and a tiny generation."""
    from .probe import run_probe

    report = run_probe()
    text = json.dumps(report, indent=2, sort_keys=True)
    if output:
        output.write_text(text + "\n", "utf-8")
    typer.echo(text)
    raise typer.Exit(0 if report["passed"] else 1)


@app.command()
def sft() -> None:
    """Planned for M4: supervised fine-tuning."""
    _planned("sft", "M4")


@app.command()
def dpo() -> None:
    """Planned for M5: direct preference optimization."""
    _planned("dpo", "M5")


@app.command()
def grpo() -> None:
    """Planned for M6: group relative policy optimization."""
    _planned("grpo", "M6")
