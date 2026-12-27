"""The release manifest: which model every build comes from, and how far each one has got.

    python packages/export/register.py            # writes docs/results/m7/release.json

A manifest whose ancestry is broken cannot be loaded. Missing work is written down with its reason,
never left out.
"""

import json
import re
import shlex
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import typer
from artifacts import BuildError
from pydantic import BaseModel, ConfigDict, Field, model_validator
from settings import SHA256, ExportConfig, load_all

CONFIGS = Path("configs/export")
STAGED = CONFIGS / "staged.json"
RELEASE = Path("docs/results/m7/release.json")
Status = Literal["missing", "built", "staged", "published", "unavailable"]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Node(_Record):
    """One origin, adapter or set of weights. `parents` are the IDs it was made from."""

    id: str
    kind: Literal["base", "adapter", "merge", "build"]
    model: str
    parents: list[str] = Field(default_factory=list)
    status: Status = "missing"
    reason: str | None = None  # why it is missing or unavailable
    revision: str | None = None
    sha256: str | None = Field(default=None, pattern=SHA256)


class AdapterNode(Node):
    kind: Literal["adapter"] = "adapter"
    stage: Literal["sft", "dpo", "grpo"]
    step: int | None = None
    quality: Literal["accepted", "exploratory", "undecided"] = "undecided"
    note: str | None = None


class BuildNode(Node):
    kind: Literal["merge", "build"] = "build"
    precision: Literal["bf16", "fp8", "awq", "q8_0", "q4_k_m"]
    scored: bool = True
    recipe_sha256: str | None = None
    parent_sha256: dict[str, str] = Field(default_factory=dict)
    lineage: dict[str, Any] | None = None
    tools: dict[str, str] = Field(default_factory=dict)
    repository: str | None = None
    path: str | None = None
    bytes: int | None = None
    facts: dict[str, Any] = Field(default_factory=dict)
    loader: str = ""
    scores: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _status_has_evidence(self) -> "BuildNode":
        if self.status in ("built", "staged", "published") and not self.sha256:
            raise ValueError(f"{self.id} is {self.status} but has no checksum")
        if self.status in ("staged", "published") and not (self.repository and self.revision):
            raise ValueError(f"{self.id} is {self.status} but names no revision")
        if self.status in ("missing", "unavailable") and not self.reason:
            raise ValueError(f"{self.id} is {self.status} without a reason")
        return self


class ModelEntry(_Record):
    model: str
    title: str
    reference: str
    bases: list[Node]
    adapters: list[AdapterNode]
    builds: list[BuildNode]


class Release(_Record):
    release: str
    models: list[ModelEntry]

    @model_validator(mode="after")
    def _ancestry_holds(self) -> "Release":
        if found := ancestry_problems(self.nodes()):
            raise ValueError("; ".join(found))
        return self

    def nodes(self) -> list[Node]:
        return [n for m in self.models for n in (*m.bases, *m.adapters, *m.builds)]

    def builds(self) -> dict[str, BuildNode]:
        return {build.id: build for model in self.models for build in model.builds}


def ancestry_problems(nodes: Sequence[Node]) -> list[str]:
    """Every way in which a build could come from something else than it claims."""
    known = {node.id: node for node in nodes}
    if len(known) != len(nodes):
        return ["two records have the same ID"]
    found = [
        f"{node.id} names a parent that is not listed: {parent}"
        for node in nodes
        for parent in node.parents
        if parent not in known
    ]
    if found:
        return found

    def ancestors(node: Node, trail: tuple[str, ...] = ()) -> set[str]:
        if node.id in trail:
            raise RecursionError(node.id)
        above = (ancestors(known[p], (*trail, node.id)) for p in node.parents)
        return set(node.parents).union(*above)

    for node in nodes:
        try:
            above = [known[name] for name in ancestors(node)]
        except RecursionError as loop:
            return [f"{loop.args[0]} is its own ancestor"]
        origins = [n.id for n in above if n.kind == "base"]
        if node.kind != "base" and len(origins) != 1:
            found.append(f"{node.id} does not lead back to exactly one original model")
        if strangers := sorted(n.id for n in above if n.model != node.model):
            found.append(f"{node.id} is a {node.model} but comes from {strangers[0]}")
        applied = [p for p in node.parents if known[p].kind == "adapter"]
        if node.kind == "adapter" and len(applied) > 1:
            found.append(f"{node.id} continues several adapters")
        if node.kind == "build" and applied:
            found.append(f"{node.id} applies an adapter; only the merge may")
        if node.kind == "merge":
            if len(applied) != 1:
                inner = [a for a in applied if any(a in ancestors(known[b]) for b in applied)]
                why = f": {inner[0]} is already part of the other" if inner else ""
                found.append(f"{node.id} must merge exactly one adapter{why}")
            if any(known[p].kind in ("merge", "build") for p in node.parents):
                found.append(f"{node.id} merges into weights that are not the original ones")
    return found


def check_lineage(config: ExportConfig, manifests: Sequence[Mapping[str, Any]]) -> None:
    """Compare the configured ancestry with what each checkpoint recorded when it was saved."""
    from temper_train.data.families import FamilySpec, TextFamily, load_specs

    spec: FamilySpec = load_specs(config.families)[config.model]
    digests = TextFamily(spec, Path()).digests
    previous = None
    for adapter, manifest in zip(config.adapters, manifests, strict=True):
        identity = manifest["training_identity"]
        settings = identity["config"]
        base = {key: settings["base"][key] for key in ("repository", "revision")}
        if identity["stage"] != adapter.stage:
            raise BuildError(f"{adapter.run} is a {identity['stage']} run, not {adapter.stage}")
        if base != config.base.model_dump():
            raise BuildError(
                f"{adapter.run} was trained on {base['repository']}@{base['revision']}"
            )
        if identity["tokenizer"] != digests:
            raise BuildError(f"{adapter.run} was trained with another tokenizer or template")
        parent = settings.get("parent")
        expected = previous and {
            "run": previous.run,
            "step": previous.step,
            "revision": previous.revision,
            "adapter_sha256": previous.adapter_sha256,
        }
        if parent != expected:
            name = parent["run"] if parent else "the base model"
            raise BuildError(f"{adapter.run} continued {name}, which is not what the config says")
        previous = adapter


def _quality(config: ExportConfig, index: int, root: Path) -> tuple[str, str | None]:
    """An adapter that missed a gate must say so. Earlier stages are only ancestors."""
    adapter = config.adapters[index]
    path = root / adapter.evidence
    if not path.exists():
        return "undecided", f"{adapter.evidence} does not exist"
    if index < len(config.adapters) - 1:
        return "accepted", "an ancestor of the released adapter"
    decision = json.loads(path.read_text("utf-8"))
    status = decision.get(adapter.key, {}).get("overall") if adapter.key else decision.get("status")
    if status == "met":
        return "accepted", None
    if not config.exploratory:
        raise BuildError(
            f"{adapter.evidence} does not record a met gate for {adapter.run}; explain it in "
            "`exploratory`, or do not release it"
        )
    return "exploratory", config.exploratory


def loader(config: ExportConfig, artifact: str) -> str:
    if config._path is None or artifact not in config.artifacts:
        return ""  # No serving job for an intermediate merge.
    return shlex.join(
        [
            "python",
            "packages/export/serve.py",
            "--config",
            str(CONFIGS / config._path.name),
            "--served-model-name",
            artifact,
        ]
    )


def entry(config: ExportConfig, staged: Mapping[str, Mapping[str, Any]], root: Path) -> ModelEntry:
    origin = f"{config.base.repository}@{config.base.revision}"
    base = Node(
        id=origin,
        kind="base",
        model=config.model,
        status="published",
        revision=config.base.revision,
    )
    adapters = []
    for index, adapter in enumerate(config.adapters):
        quality, note = _quality(config, index, root)
        above = [origin, *([config.adapters[index - 1].id] if index else [])]
        adapters.append(
            AdapterNode(
                id=adapter.id,
                model=config.model,
                parents=above,
                stage=adapter.stage,
                step=adapter.step,
                revision=adapter.revision,
                sha256=adapter.adapter_sha256,
                status="built" if adapter.pinned else "missing",
                reason=None if adapter.pinned else f"{adapter.evidence} has not selected it yet",
                quality=quality,
                note=note,
            )
        )
    merged = config.artifact("bf16")
    builds = []
    for precision in dict.fromkeys(("bf16", *config.builds)):
        name = config.artifact(precision)
        is_merge = precision == "bf16"
        known = dict(staged.get(name, {}))
        parents = [origin, config.final.id] if is_merge else [merged]
        if known.get("status") in ("built", "staged", "published"):
            if (
                not all(a.pinned for a in config.adapters)
                or known.get("lineage") != config.lineage()
            ):
                raise BuildError(f"{name} was built from another base or adapter checkpoint")
            digests = known.get("parent_sha256", {})
            if is_merge:
                if (
                    set(digests) != set(parents)
                    or not re.fullmatch(SHA256, digests[origin])
                    or digests[config.final.id] != config.final.adapter_sha256
                    or known.get("recipe_sha256") != config.merge_recipe(digests).digest
                ):
                    raise BuildError(f"{name} has missing or incorrect merge parent checksums")
            elif merged not in digests or (
                merged in staged and digests[merged] != staged[merged]["sha256"]
            ):
                raise BuildError(f"{name} has a missing or outdated {merged} parent")
        builds.append(
            BuildNode(
                id=name,
                kind="merge" if is_merge else "build",
                model=config.model,
                parents=parents,
                precision=precision,
                scored=precision in config.builds,
                loader=loader(config, name),
                **(known or {"reason": "not built; " + _blocker(config)}),
            )
        )
    return ModelEntry(
        model=config.model,
        title=config.title,
        reference=config.artifact(config.reference),
        bases=[base],
        adapters=adapters,
        builds=builds,
    )


def _blocker(config: ExportConfig) -> str:
    if config.final.pinned:
        return "run packages/export/merge.py"
    return f"the adapter of {config.final.run} has not been selected"


def outdated(builds: Mapping[str, BuildNode]) -> dict[str, str]:
    """Builds whose parent was replaced since. Their scores describe weights nobody has now."""
    return {
        name: parent
        for name, build in builds.items()
        for parent, digest in build.parent_sha256.items()
        if parent in builds and builds[parent].sha256 not in (None, digest)
    }


def build_release(name: str, configs: Iterable[ExportConfig], root: Path) -> Release:
    path = root / STAGED
    staged = json.loads(path.read_text("utf-8")) if path.exists() else {}
    entries = [entry(config, staged, root) for config in configs]
    known = {build.id for model in entries for build in model.builds}
    if strangers := sorted(staged.keys() - known):
        raise BuildError(f"{STAGED} lists {strangers[0]}, which no config defines")
    return Release(release=name, models=entries)


def read_release(path: Path) -> Release:
    return Release.model_validate_json(path.read_text("utf-8"))


def main(
    release: str = typer.Option("temper-v0.1", help="Stable ID of this release."),
    output: Path = typer.Option(RELEASE),
) -> None:
    """Write the release manifest from the configs, the decisions and the staged builds."""
    root = Path.cwd()
    try:
        document = build_release(release, load_all(root / CONFIGS), root)
    except (BuildError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from None
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document.model_dump_json(indent=2) + "\n", "utf-8")
    builds = document.builds()
    for name, parent in outdated(builds).items():
        typer.echo(f"{name} was made from an older {parent}; build and score it again")
    counts: dict[str, int] = {}
    for build in builds.values():
        if build.scored:
            counts[build.status] = counts.get(build.status, 0) + 1
    typer.echo(json.dumps({"wrote": str(output), "scored_builds": counts}))


if __name__ == "__main__":
    typer.run(main)
