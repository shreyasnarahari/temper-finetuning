"""Command line for training. Heavy imports stay inside the command that needs them."""

import json
import os
from pathlib import Path
from typing import Any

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


ConfigOption = typer.Option(..., "--config", help="Run configuration in configs/train.")


def _refuse(error: object) -> typer.Exit:
    typer.echo(f"error: {error}", err=True)
    return typer.Exit(2)


@app.command()
def parity(
    output: Path = typer.Option(Path("docs/results/m3/parity.json"), help="Report to write."),
) -> None:
    """Compare the scratch LoRA, DPO and GRPO with PEFT and TRL. Needs the parity environment."""
    from .scratch import parity as checks

    rows = checks.run()
    found = checks.problems(rows)
    document = checks.report(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=1) + "\n", "utf-8")
    typer.echo(json.dumps({"passed": not found, "comparisons": len(rows), **document["worst"]}))
    for problem in found[:20]:
        typer.echo(problem, err=True)
    raise typer.Exit(1 if found else 0)


@app.command()
def curve(
    config: Path = typer.Option(..., "--config", help="Comparison in configs/train."),
    output_dir: Path = typer.Option(..., envvar="TEMPER_OUTPUT_DIR"),
    dtype: str | None = typer.Option(None, help="fp32 for a deterministic replay."),
) -> None:
    """Train one model twice, with the scratch LoRA and with PEFT, and compare the losses."""
    import torch
    from transformers import AutoModelForCausalLM

    from .data.families import load_specs, open_family
    from .scratch import curve as curves

    root = Path.cwd()
    settings = curves.load_curve(config)
    if dtype is not None:
        settings = curves.CurveConfig.model_validate(
            settings.model_dump() | {"dtype": dtype, "name": f"{settings.name}-{dtype}"}
        )
    if settings.dtype == "fp32":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    _fetch(root, settings.imports)
    family = open_family(load_specs(root / settings.families)[settings.family])
    ids, examples = curves.load_rows(settings, root, family)
    kind = torch.bfloat16 if settings.dtype == "bf16" else torch.float32
    for name in curves.IMPLEMENTATIONS:
        model = AutoModelForCausalLM.from_pretrained(
            settings.repository, revision=settings.revision, dtype=kind
        ).to("cuda")
        pad = family.token_id(family.spec.pad)
        curves.train(model, settings, name, ids, examples, pad, output_dir / name)
        del model
        torch.cuda.empty_cache()
    result = curves.compare_curves(output_dir / "scratch", output_dir / "peft", settings)
    # The entrypoint uploads files at the top of the directory only.
    for name in curves.IMPLEMENTATIONS:
        text = (output_dir / name / "trace.jsonl").read_text("utf-8")
        (output_dir / f"trace-{name}.jsonl").write_text(text, "utf-8")
    (output_dir / "curve.json").write_text(json.dumps(result, indent=2) + "\n", "utf-8")
    (output_dir / "curve.svg").write_text(curves.draw(output_dir, settings), "utf-8")
    typer.echo(json.dumps(result, indent=2))
    raise typer.Exit(0 if result["first_differing_input"] is None else 1)


def _dataset_store(name: str) -> Any:
    """Where frozen directories are published: a private dataset repository, or a local one."""
    from temper_engine.remote import HubStore, LocalStore

    if local := os.environ.get("TEMPER_STORE_DIR"):
        return LocalStore(Path(local), f"frozen-{name}")
    if repo := os.environ.get("TEMPER_DATA_REPO"):
        store = HubStore(repo, f"frozen/{name}", repo_type="dataset")
        store.require_private()
        return store
    return None


def _fetch(root: Path, path: Path) -> None:
    """Download a frozen directory by its tag when it is not here. Digests are checked later."""
    if (root / path / "manifest.json").exists():
        return
    store = _dataset_store(path.name)
    if store is not None:
        store.download(f"{path.as_posix()}/", root, path.name)


@app.command()
def mix(
    config: Path = ConfigOption,
    output: Path | None = typer.Option(None, help="Defaults to data/<name>."),
    processes: int = typer.Option(6, min=1),
) -> None:
    """Choose the ordered rows of a training mixture. Runs in the CPU environment."""
    from temper_engine.overlap import EvaluationMismatchError, load_evaluation
    from temper_sandbox.core.identity import sandbox_hash

    from .data import mix as mixing

    root = Path.cwd()
    try:
        settings = mixing.load_config(config)
        target = output or root / "data" / settings.name
        evaluation = load_evaluation(root, settings.evaluation, sandbox_hash())
        if not evaluation.frozen and not settings.parent.allow_candidate:
            raise mixing.MixError("the evaluation suite is provisional; freeze it first")
        pool, excluded, digest, digests = mixing.load_pool(
            settings, root, evaluation, processes=processes
        )
        built = mixing.build_mixture(settings, pool, excluded, digest, digests)
        document = mixing.write(built, target)
    except (mixing.MixError, EvaluationMismatchError, FileNotFoundError, ValueError) as error:
        raise _refuse(error) from None
    typer.echo(
        json.dumps({name: row["ids_sha256"] for name, row in document["subsets"].items()}, indent=2)
    )


@app.command()
def publish(directory: Path = typer.Argument(..., help="data/<name>, with a manifest.")) -> None:
    """Upload a finished directory to the private dataset repository, so that jobs can fetch it."""
    if directory.parent != Path("data") or not (directory / "manifest.json").exists():
        raise _refuse(f"{directory} is not a finished directory under data/")
    store = _dataset_store(directory.name)
    if store is None:
        raise _refuse("set TEMPER_DATA_REPO to the private dataset repository")
    files = {path.as_posix(): path for path in sorted(directory.rglob("*")) if path.is_file()}
    revision = store.commit(files, f"freeze {directory.name}", store.head())
    store.pin(directory.name, revision)
    typer.echo(revision)


@app.command()
def inspect(
    config: Path = ConfigOption,
    count: int = typer.Option(3, min=0, help="Masked rows to print."),
) -> None:
    """Show the resolved run and, once the mixture exists, some masked rows. Needs no GPU."""
    from .config import load_sft, resolved
    from .data.masking import show
    from .data.rows import MixError
    from .sft import load_data

    settings = load_sft(config)
    root = Path.cwd()
    unknown = settings.data.order_sha256 or "unknown"
    typer.echo(json.dumps(resolved(settings, settings.identity(unknown, {}))["derived"], indent=2))
    try:
        for path in (settings.data.parent, settings.data.mixture):
            _fetch(root, path)
        data = load_data(settings, root)
    except (MixError, ValueError, RuntimeError) as error:
        raise _refuse(error) from None
    for name, example in list(zip(data.ids, data.examples, strict=True))[:count]:
        typer.echo(f"\n{name}: {len(example.input_ids)} tokens, {example.supervised} supervised")
        typer.echo(show(data.family, example))


def _training(config: Path) -> tuple[Any, Any]:
    """The configuration and its rows. Unsloth has to be imported before transformers."""
    from .config import ConfigError, load_sft

    settings = load_sft(config)
    if settings.loader == "unsloth":
        import unsloth  # noqa: F401
    from .sft import load_data

    if settings.data.order_sha256 is None:
        raise ConfigError("data.order_sha256 is not pinned; take it from `temper-train mix`")
    for path in (settings.data.parent, settings.data.mixture):
        _fetch(Path.cwd(), path)
    return settings, load_data(settings, Path.cwd())


@app.command()
def qualify(
    config: Path = ConfigOption,
    output_dir: Path = typer.Option(..., envvar="TEMPER_OUTPUT_DIR"),
) -> None:
    """Check memory, learning and speed on this card before the paid run."""
    from .data.rows import MixError

    try:
        settings, data = _training(config)
        from .qualify import qualify as check

        report = check(settings, data, output_dir)
    except (MixError, ValueError) as error:
        raise _refuse(error) from None
    typer.echo(json.dumps({**report["checks"], "passed": report["passed"]}, indent=2))
    raise typer.Exit(0 if report["passed"] else 1)


@app.command()
def sft(
    config: Path = ConfigOption,
    resume: bool = typer.Option(False, "--resume", help="Continue from the newest checkpoint."),
    stop_after_checkpoint: int | None = typer.Option(
        None,
        envvar="TEMPER_STOP_AFTER_CHECKPOINT",
        help="Stop once this milestone update is committed. The schedule keeps its full length.",
    ),
    run_id: str = typer.Option(..., envvar="TEMPER_RUN_ID"),
    attempt_id: str = typer.Option(..., envvar="TEMPER_ATTEMPT_ID"),
    output_dir: Path = typer.Option(..., envvar="TEMPER_OUTPUT_DIR"),
) -> None:
    """Fine-tune one model on one subset of the mixture."""
    from .checkpoint import ConflictingCheckpointError, NoRecoveryPointError
    from .data.rows import MixError
    from .hub_ckpt import open_store
    from .identity import IncompatibleRunError
    from .smoke import StopFlag

    stop = StopFlag()
    stop.install()
    try:
        settings, data = _training(config)
        from .sft import TrainingHaltedError, run_sft

        code = run_sft(
            settings,
            data,
            open_store(run_id),
            attempt_id=attempt_id,
            output_dir=output_dir,
            resume=resume,
            stop_after=stop_after_checkpoint,
            stop=stop,
        )
    except (NoRecoveryPointError, IncompatibleRunError, ConflictingCheckpointError) as error:
        typer.echo(str(error), err=True)
        missing = isinstance(error, NoRecoveryPointError)
        raise typer.Exit(exits.NO_RECOVERY_POINT if missing else exits.INCOMPATIBLE) from error
    except (MixError, ValueError) as error:
        raise _refuse(error) from None
    except TrainingHaltedError as error:
        typer.echo(f"halted: {error}", err=True)
        raise typer.Exit(1) from error
    raise typer.Exit(code)


@app.command()
def dpo() -> None:
    """Planned for M5: direct preference optimization."""
    _planned("dpo", "M5")


@app.command()
def grpo() -> None:
    """Planned for M6: group relative policy optimization."""
    _planned("grpo", "M6")
