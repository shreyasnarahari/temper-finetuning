"""Command line for training. Heavy imports stay inside the command that needs them."""

import json
import os
import shutil
from pathlib import Path
from typing import Any

import typer

from . import exits
from .halting import StopFlag, TrainingHaltedError

app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="Train Temper models with portable checkpoints.",
)


@app.callback()
def main() -> None:
    """Train Temper models with portable checkpoints."""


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
    from .smoke import SmokeConfig, run_smoke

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
    """Download a frozen directory by its tag when it is not here. Digests are checked later.

    It gets its name only when it is complete. An interrupted download can leave the small manifest
    without the shards, and nothing would fetch them later.
    """
    target = root / path
    if (target / "manifest.json").exists():
        return
    store = _dataset_store(path.name)
    if store is None:
        return
    if target.exists():
        raise ValueError(f"{target} has no manifest; move it away, then it is downloaded again")
    partial = target.with_name(f".{path.name}.partial")  # kept after a failure, to continue from
    store.download(f"{path.as_posix()}/", partial, path.name)
    if (partial / path).exists():
        (partial / path).rename(target)
    shutil.rmtree(partial, ignore_errors=True)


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


def _import_unsloth_first(settings: Any) -> None:
    """It patches transformers and trl, and only does so completely before they are loaded."""
    if settings.loader == "unsloth":
        import unsloth  # noqa: F401


def _training(config: Path) -> tuple[Any, Any]:
    """The configuration and its rows. Unsloth has to be imported before transformers."""
    from .config import ConfigError, load_sft

    settings = load_sft(config)
    if settings.data.order_sha256 is None:
        raise ConfigError("data.order_sha256 is not pinned; take it from `temper-train mix`")
    _import_unsloth_first(settings)
    from .sft import load_data

    for path in (settings.data.parent, settings.data.mixture):
        _fetch(Path.cwd(), path)
    return settings, load_data(settings, Path.cwd())


@app.command()
def qualify(
    config: Path = ConfigOption,
    output_dir: Path = typer.Option(..., envvar="TEMPER_OUTPUT_DIR"),
    stage: str = typer.Option("sft", help="sft, dpo or grpo."),
) -> None:
    """Check memory, learning and speed on this card before the paid run."""
    from .data.rows import MixError

    if stage in ("dpo", "grpo"):
        report = _guarded(lambda: _qualify_continued(stage, config, output_dir))
        typer.echo(json.dumps({**report["checks"], "passed": report["passed"]}, indent=2))
        raise typer.Exit(0 if report["passed"] else 1)
    if stage != "sft":
        raise typer.BadParameter("the stage is sft, dpo or grpo")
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
    from .identity import IncompatibleRunError
    from .store import StoreError

    stop = StopFlag()
    stop.install()
    try:
        settings, data = _training(config)
        from .hub_ckpt import open_store  # imports transformers, so not before Unsloth
        from .sft import run_sft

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
    except (MixError, StoreError, ValueError, FileNotFoundError) as error:
        raise _refuse(error) from None
    except TrainingHaltedError as error:
        typer.echo(f"halted: {error}", err=True)
        raise typer.Exit(1) from error
    raise typer.Exit(code)


# M5 and M6


def _guarded(action: Any) -> Any:
    """Run something and turn every expected refusal into its exit code."""
    from .checkpoint import ConflictingCheckpointError, NoRecoveryPointError
    from .data.curriculum import NothingToPractiseError
    from .data.policy_samples import SampleError
    from .data.rows import MixError
    from .identity import IncompatibleRunError
    from .rewards import PromptReplayError
    from .store import StoreError

    try:
        return action()
    except (NoRecoveryPointError, IncompatibleRunError, ConflictingCheckpointError) as error:
        typer.echo(str(error), err=True)
        missing = isinstance(error, NoRecoveryPointError)
        raise typer.Exit(exits.NO_RECOVERY_POINT if missing else exits.INCOMPATIBLE) from error
    except (TrainingHaltedError, NothingToPractiseError, PromptReplayError) as error:
        typer.echo(f"halted: {error}", err=True)
        raise typer.Exit(1) from error
    except (MixError, SampleError, StoreError, ValueError, FileNotFoundError) as error:
        raise _refuse(error) from None


def _evaluation(root: Path) -> Any:
    """Every evaluation instruction, for keeping it out of the training data."""
    from temper_engine.overlap import load_evaluation
    from temper_sandbox.core.identity import sandbox_hash

    from .data.rows import MixError

    found = load_evaluation(root, Path("configs/eval/suites.yaml"), sandbox_hash())
    if not found.frozen:
        raise MixError("the evaluation suite is provisional; freeze it first")
    return found


def _pinned_dataset(root: Path, path: Path, expected: str | None) -> str:
    from .data.policy_samples import dataset_digest
    from .data.rows import MixError

    _fetch(root, path)
    actual = dataset_digest(root / path)
    if expected is None:
        raise MixError(f"pin the dataset of this run to {actual} first")
    if actual != expected:
        raise MixError(f"{path} has manifest {actual}, the config pins {expected}")
    return actual


StoreDirectory = typer.Option(
    Path.home() / ".cache" / "temper" / "samples",
    "--store",
    envvar="TEMPER_SAMPLE_STORE",
    help="On a local disk, because SQLite files on a shared mount can be corrupted.",
)


def _sample_file(settings: Any, store: Path) -> Path:
    return store / f"{settings.run}.sqlite"


def _live_trace(settings: Any, task_id: str) -> Any:
    """What the server behind TEMPER_LLM_BASE_URL says and is, on one dev task."""
    import asyncio

    from temper_engine.llm import ChatEndpoint
    from temper_sandbox.domains import load_domain

    from .data.families import load_specs, open_family
    from .data.policy_samples import observe_server

    domain, template, seed = task_id.split("/")
    task = load_domain(domain).task(template, int(seed), "dev")
    family = open_family(load_specs(Path.cwd() / settings.families)[settings.family])
    base = f"{settings.base.repository}@{settings.base.revision}"

    async def ask() -> Any:
        async with ChatEndpoint.from_environment() as endpoint:
            await endpoint.verify(settings.sampling.served_name)
            return await observe_server(endpoint, family, base, task)

    return asyncio.run(ask())


@app.command("record-loading")
def record_loading(
    config: Path = ConfigOption,
    task_id: str = typer.Option(..., "--task", help="A dev task. It never enters training."),
    output: Path = typer.Option(Path("docs/results/m4/loading-ministral3-14b.json")),
) -> None:
    """Record one greedy dev episode of the served SFT adapter, right after M4 has scored it."""
    from temper_engine.llm import EndpointError

    from .config import load_dpo

    try:
        found = _live_trace(load_dpo(config), task_id)
    except (EndpointError, RuntimeError, ValueError) as error:
        raise _refuse(error) from None
    if found.adapter is None:
        raise _refuse("the server answers with the bare base model")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(found.model_dump_json(indent=1) + "\n", "utf-8")
    typer.echo(f"wrote {output} for {found.adapter}")


def _sample_store(root: Path, settings: Any, store: Path, evaluation: Any, *, create: bool) -> Any:
    """Sampling and pair construction must agree on every input to the stored attempts."""
    from .data import policy_samples as samples
    from .data.families import load_specs

    path = _sample_file(settings, store)
    if not create and not path.is_file():
        raise samples.SampleError(f"{path} does not exist")
    step, revision, adapter_sha256 = settings.parent.pinned()
    rules = settings.sampling
    digest = _pinned_dataset(root, rules.dataset, rules.dataset_sha256)
    family = load_specs(root / settings.families)[settings.family]
    found, dropped = samples.eligible_tasks(root / rules.dataset, evaluation, rules.exclude)
    typer.echo(json.dumps({"tasks": len(found), "left_out": dict(dropped)}), err=True)
    adapter = f"{settings.parent.run}/{step}@{revision}"
    schedule = samples.make_schedule(
        found,
        parent=f"{settings.base.repository}@{settings.base.revision}+{adapter}#bf16",
        family=family.parser,
        temperature=rules.temperature,
        top_p=rules.top_p,
        max_tokens=rules.max_tokens,
        attempts=rules.attempts,
        seed=settings.seed,
        dataset_sha256=digest,
        adapter_sha256=adapter_sha256,
        exclude=rules.exclude,
        retries=rules.retries,
    )
    return samples.SampleStore(path, schedule, rules.retries)


@app.command()
def sample(
    config: Path = ConfigOption,
    store: Path = StoreDirectory,
    trace: Path = typer.Option(
        Path("docs/results/m4/loading-ministral3-14b.json"),
        help="From `record-loading`. The server must repeat it before anything is sampled.",
    ),
    handle: str = typer.Option(..., envvar="TEMPER_ATTEMPT_ID", help="A new name per client."),
    tasks: int | None = typer.Option(None, min=1, help="Only the first tasks, for a profile."),
    concurrency: int = typer.Option(64, min=1),
    hourly_usd: float | None = typer.Option(None, help="Price of the server, for the report."),
) -> None:
    """Sample the parent behind TEMPER_LLM_BASE_URL several times per training task."""
    import asyncio

    from temper_engine.config import local_directory
    from temper_engine.llm import ChatEndpoint, EndpointError
    from temper_engine.store import single_writer

    from .config import load_dpo
    from .data import policy_samples as samples

    root, settings = Path.cwd(), load_dpo(config)

    def check_server() -> None:
        _, revision, _ = settings.parent.pinned()
        recorded = samples.LoadingTrace.model_validate_json(trace.read_text("utf-8"))
        problems = samples.loading_problems(recorded, _live_trace(settings, recorded.task_id))
        if recorded.adapter != f"{settings.parent.run}@{revision}":
            problems.append(f"the trace belongs to {recorded.adapter}, not to the pinned parent")
        if problems:
            raise samples.SampleError("wrong server: " + "; ".join(problems))

    async def play(book: samples.SampleStore) -> float:
        options = {"concurrency": concurrency, "context": settings.context}
        async with ChatEndpoint.from_environment(**options) as endpoint:
            await endpoint.verify(settings.sampling.served_name)
            started = asyncio.get_running_loop().time()
            policies = samples.endpoint_policies(endpoint, book.schedule)
            await samples.sample(book, policies, handle, concurrency=concurrency, tasks=tasks)
            return asyncio.get_running_loop().time() - started

    store = _guarded(lambda: local_directory(store, "TEMPER_SAMPLE_STORE"))
    with single_writer(store):  # whoever held this lock before has stopped
        book = _guarded(
            lambda: _sample_store(root, settings, store, _evaluation(root), create=True)
        )
        _guarded(check_server)
        for old in book.open_handles():
            book.reconcile(old)
        previous = book.completed()
        try:
            seconds = asyncio.run(play(book))
        except EndpointError as error:
            raise _refuse(error) from None
        found = samples.report(book, seconds=seconds, hourly_usd=hourly_usd, previous=previous)
    typer.echo(json.dumps(found, indent=2))
    raise typer.Exit(0 if set(found["slots"]) <= {"complete", "lost"} or tasks else 1)


@app.command()
def pairs(
    config: Path = ConfigOption,
    store: Path = StoreDirectory,
    output: Path = typer.Option(Path("docs/results/m5/pairs.json"), help="Counts and IDs only."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Only estimate the yield so far."),
) -> None:
    """Build preference pairs from the samples and the imported preferences."""
    from .config import load_dpo
    from .data import pairs as building
    from .data.families import load_specs, open_family
    from .data.policy_samples import dataset_digest, report

    root, settings = Path.cwd(), load_dpo(config)
    rules = settings.pairs

    def build() -> dict[str, Any]:
        settings.parent.pinned()
        evaluation = _evaluation(root)
        book = _sample_store(root, settings, store, evaluation, create=False)
        family = open_family(load_specs(root / settings.families)[settings.family])
        policy = building.from_samples(
            book, evaluation, family, context=settings.context, per_task=rules.per_task
        )
        sampled = report(book)
        if dry_run:
            empty = building.Built()
            return building.summarize(policy, empty, [], sampled, rules.target)
        _fetch(root, rules.imports)
        room = building.import_quota(len(policy.rows), rules.imported, rules.imported_share)
        imported = building.from_imports(
            building.read_import_pairs(root / rules.imports),
            evaluation,
            family,
            context=settings.context,
            count=room,
            seed=settings.seed,
        )
        document = building.write(
            policy,
            imported,
            root / settings.data.path,
            version=settings.data.path.name,
            seed=settings.seed,
            parents={
                "dataset": book.schedule.dataset_sha256,
                "imports": dataset_digest(root / rules.imports),
                "policy": book.schedule.parent,
                "schedule": book.schedule.revision,
            },
            sampled=sampled,
            wanted=rules.target,
        )
        rows, _ = building.read_pairs(root / settings.data.path)
        found = building.public_report(document, rows)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(found, indent=1) + "\n", "utf-8")
        return document["summary"]

    found = _guarded(build)
    typer.echo(json.dumps(found, indent=2))
    if not dry_run:
        typer.echo(f"pin data.rows: {found['pairs']}, data.order_sha256: {found['order_sha256']}")


@app.command()
def prompts(
    config: Path = ConfigOption,
    output: Path = typer.Option(Path("docs/results/m6/prompts.json"), help="Counts only."),
) -> None:
    """Cut the verified trajectories of a frozen version into single decisions for GRPO."""
    from .config import ConfigError, load_grpo
    from .data import prompts as cutting
    from .data.families import load_specs, open_family

    root, settings = Path.cwd(), load_grpo(config)

    def build() -> dict[str, Any]:
        rules = settings.prompts
        if rules is None:
            raise ConfigError("the config has no `prompts` section")
        digest = _pinned_dataset(root, rules.dataset, rules.dataset_sha256)
        family = open_family(load_specs(root / settings.families)[settings.family])
        records = cutting.read_trajectories(root / rules.dataset)
        found = cutting.cut_all(records, _evaluation(root), family, settings.prompt_tokens)
        rows = cutting.choose(found.rows, rules.count, rules.per_template, settings.seed)
        document = cutting.write(
            found,
            rows,
            root / settings.data.path,
            version=settings.data.path.name,
            parents={"dataset": digest},
            seed=settings.seed,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(document["summary"], indent=1) + "\n", "utf-8")
        return document["summary"]

    found = _guarded(build)
    typer.echo(json.dumps({k: v for k, v in found.items() if k != "support_by_template"}, indent=2))
    typer.echo(f"pin data.ids_sha256: {found['ids_sha256']}")


def _start(settings: Any, output_dir: Path) -> Any:
    """The loader for a run that continues from a pinned SFT checkpoint."""
    from .hub_ckpt import open_store
    from .parents import continued, fetch_parent

    parent = fetch_parent(settings.parent, open_store(settings.parent.run), output_dir / "parent")
    return continued(parent)


def _load_dpo(config: Path) -> tuple[Any, Any]:
    from .config import ConfigError, load_dpo

    settings = load_dpo(config)
    settings.parent.pinned()
    if settings.data.order_sha256 is None:
        raise ConfigError("data.order_sha256 is not pinned; take it from `temper-train pairs`")
    _import_unsloth_first(settings)
    from .dpo import load_pairs

    _fetch(Path.cwd(), settings.data.path)
    return settings, load_pairs(settings, Path.cwd())


def _load_grpo(config: Path) -> tuple[Any, Any]:
    from .config import ConfigError, load_grpo

    settings = load_grpo(config)
    settings.parent.pinned()
    if settings.data.ids_sha256 is None:
        raise ConfigError("data.ids_sha256 is not pinned; take it from `temper-train prompts`")
    _import_unsloth_first(settings)
    from .grpo import load_prompts

    _fetch(Path.cwd(), settings.data.path)
    return settings, load_prompts(settings, Path.cwd())


def _qualify_continued(stage: str, config: Path, output_dir: Path) -> dict[str, Any]:
    settings, data = (_load_dpo if stage == "dpo" else _load_grpo)(config)
    loader = _start(settings, output_dir)
    from . import qualify_rl

    check = qualify_rl.qualify_dpo if stage == "dpo" else qualify_rl.qualify_grpo
    return check(settings, data, output_dir, loader)


ResumeOption = typer.Option(False, "--resume", help="Continue from the newest checkpoint.")
StopOption = typer.Option(
    None,
    envvar="TEMPER_STOP_AFTER_CHECKPOINT",
    help="Stop once this milestone update is committed. The schedule keeps its full length.",
)
RunOption = typer.Option(..., envvar="TEMPER_RUN_ID")
AttemptOption = typer.Option(..., envvar="TEMPER_ATTEMPT_ID")
OutputOption = typer.Option(..., envvar="TEMPER_OUTPUT_DIR")


@app.command()
def dpo(
    config: Path = ConfigOption,
    resume: bool = ResumeOption,
    stop_after_checkpoint: int | None = StopOption,
    run_id: str = RunOption,
    attempt_id: str = AttemptOption,
    output_dir: Path = OutputOption,
) -> None:
    """Preference training of the selected SFT adapter against its base model."""

    stop = StopFlag()
    stop.install()

    def train() -> int:
        settings, data = _load_dpo(config)
        loader = _start(settings, output_dir)
        from .dpo import run_dpo
        from .hub_ckpt import open_store

        return run_dpo(
            settings,
            data,
            open_store(run_id),
            loader=loader,
            attempt_id=attempt_id,
            output_dir=output_dir,
            resume=resume,
            stop_after=stop_after_checkpoint,
            stop=stop,
            branch_store=open_store,
        )

    raise typer.Exit(_guarded(train))


@app.command()
def grpo(
    config: Path = ConfigOption,
    resume: bool = ResumeOption,
    stop_after_checkpoint: int | None = StopOption,
    run_id: str = RunOption,
    attempt_id: str = AttemptOption,
    output_dir: Path = OutputOption,
) -> None:
    """Practise single decisions with rewards that the sandbox computes."""

    stop = StopFlag()
    stop.install()

    def train() -> int:
        settings, data = _load_grpo(config)
        loader = _start(settings, output_dir)
        from .grpo import run_grpo
        from .hub_ckpt import open_store

        return run_grpo(
            settings,
            data,
            open_store(run_id),
            loader=loader,
            attempt_id=attempt_id,
            output_dir=output_dir,
            resume=resume,
            stop_after=stop_after_checkpoint,
            stop=stop,
        )

    raise typer.Exit(_guarded(train))


@app.command()
def review(
    source: Path = typer.Argument(..., help="review-<step>.json from the output of a GRPO run."),
    run: str = typer.Option(..., "--run", help="Run ID, because a rollback repeats steps."),
    trace: str = typer.Option(..., help="Where the private completions are kept."),
    output: Path = typer.Option(Path("docs/results/m6/reviews")),
) -> None:
    """Write the sheet that a reviewer fills in. It holds IDs and scores, never the text."""
    from .reviews import ReviewError, write_sheet

    try:
        typer.echo(str(write_sheet(source, output, run, trace)))
    except (ReviewError, FileNotFoundError) as error:
        raise _refuse(error) from None
