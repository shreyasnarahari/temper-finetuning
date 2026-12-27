"""One job: merge a model, prove the merge, convert it and stage every result.

    python packages/export/build.py --config configs/export/gemma4_e4b.yaml \
        --steps merge,prove,gguf,quantize --push

Finished builds are reused, so an interrupted job repeats only what is missing. The merge is cheap
and always gives the same bytes. Two jobs for one model may therefore each make their own copy.
"""

import json
from pathlib import Path
from typing import Any

import typer
from artifacts import Build, BuildError
from settings import ExportConfig, load_config

STEPS = ("merge", "prove", "gguf", "quantize")


def run(
    config: ExportConfig, path: Path, steps: tuple[str, ...], workspace: Path, output: Path
) -> list[Build]:
    """The scored builds of these steps. Nothing is converted when the proof has failed."""
    import merge as merging
    from register import check_lineage

    checkpoints = merging.fetch_adapters(config, workspace / "adapters")
    check_lineage(config, [manifest for _, manifest in checkpoints])
    base, adapter = merging.fetch_base(config), checkpoints[-1][0]
    merged = merging.merge(config, base, adapter, workspace)
    if "prove" in steps:
        verdict = merging.prove(config, path, base, adapter, merged, workspace / "traces")
        document = {"sha256": merged.sha256, **verdict, "merge": merged.manifest["facts"]}
        (output / f"merge-{config.model}.json").write_text(json.dumps(document, indent=2), "utf-8")
        if verdict["status"] != "passed":
            raise BuildError(f"the merge of {config.model} is not proven: {verdict['status']}")
    builds = [merged] if "bf16" in config.builds else []
    if "gguf" in steps:
        import to_gguf

        builds += to_gguf.build(config, merged, workspace)
    if "quantize" in steps:
        import quantize

        builds += quantize.build(config, merged, workspace)
    return builds


def push(builds: list[Build], repository: str, output: Path) -> dict[str, Any]:
    """Stage each build and leave its pin in the job's records."""
    from publish import evaluation_hits, record, stage

    hits, pins = evaluation_hits(Path.cwd()), {}
    for build in builds:
        artifact = build.manifest["artifact"]
        pins[artifact] = stage(build, repository, hits)
        record(output / "staged.json", artifact, pins[artifact])
    return pins


def main(
    config: Path = typer.Option(..., "--config"),
    steps: str = typer.Option(",".join(STEPS), help="Comma-separated."),
    stage_builds: bool = typer.Option(False, "--push", help="Upload to the private repository."),
    repository: str | None = typer.Option(None, envvar="TEMPER_CKPT_REPO"),
    workspace: Path = typer.Option(Path("/tmp/temper-export"), envvar="TEMPER_EXPORT_DIR"),
    output: Path = typer.Option(Path("outputs/export"), envvar="TEMPER_OUTPUT_DIR"),
) -> None:
    """Make the builds of one model that this machine can make."""
    wanted = tuple(steps.split(","))
    if unknown := set(wanted) - set(STEPS):
        raise typer.BadParameter(f"unknown steps {sorted(unknown)}")
    output.mkdir(parents=True, exist_ok=True)
    try:
        if stage_builds and not repository:
            raise BuildError("set TEMPER_CKPT_REPO to stage the builds")
        builds = run(load_config(config), config, wanted, workspace, output)
        if stage_builds:
            assert repository is not None
            push(builds, repository, output)
    except BuildError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from None
    for build in builds:
        row = {"artifact": build.manifest["artifact"], "sha256": build.sha256}
        typer.echo(json.dumps({**row, "bytes": build.manifest["bytes"]}))


if __name__ == "__main__":
    typer.run(main)
