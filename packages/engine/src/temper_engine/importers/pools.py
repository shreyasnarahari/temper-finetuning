"""Build every public pool from downloaded files, or explain why one is missing."""

import json
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from temper_sandbox.core.hashing import canonical_json, stable_hash
from temper_sandbox.core.identity import sandbox_hash

from ..dataset import FileEntry, file_problems, file_sha256, write_manifest, write_shards
from ..overlap import EvaluationIndex, load_evaluation
from ..parallel import workers
from ..provenance import prohibited
from ..similarity import DuplicateIndex
from . import toucan, when2call, xlam
from .base import (
    STAGES,
    Example,
    ImportEnvelope,
    Report,
    collect,
    deduplicate,
    resembles_heldout,
    sample,
)

CURVE = "curve/when2call_sft.json"
REPEATS = "removed/duplicates.jsonl"
SOURCES = frozenset({"when2call", "xlam", "toucan"})


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Pool(_Section):
    """Files are named below the raw directory and pinned by checksum."""

    cap: int = Field(ge=1)
    files: dict[str, str] = Field(default_factory=dict)
    excluded: str | None = None  # why this pool has no rows

    @model_validator(mode="after")
    def _has_files_or_a_reason(self) -> "Pool":
        if bool(self.files) == bool(self.excluded):
            raise ValueError("a pool has pinned files or a reason for its exclusion")
        return self


class ImportConfig(_Section):
    version: str
    seed: int
    evaluation: str
    curve_rows: int
    when2call_train_sft: Pool
    when2call_train_pref: Pool
    toucan: Pool
    xlam: Pool


def load_imports(path: Path) -> ImportConfig:
    return ImportConfig.model_validate(yaml.safe_load(path.read_text("utf-8")))


# Every file is converted in its own process. The parent removes repeats and draws the sample.
_evaluation: EvaluationIndex | None = None


def _start(root: Path, suites: str) -> None:
    global _evaluation
    _evaluation = load_evaluation(root, Path(suites), sandbox_hash())


def _rows(pool: str, name: str, path: Path) -> tuple[Iterable[Any], Callable[[Any], Example]]:
    if pool == "when2call_train_sft":
        return when2call.rows(path), when2call.convert_sft
    if pool == "when2call_train_pref":
        return when2call.rows(path), when2call.convert_preference
    if pool == "xlam":
        return xlam.rows(path), xlam.convert
    return toucan.rows(path, name.split("/")[-2]), toucan.convert


def _convert(job: tuple[str, str, Path, str]) -> tuple[Report, list[Example]]:
    pool, name, path, expected = job
    if file_sha256(path) != expected:
        raise RuntimeError(f"{path} is not the pinned file")
    assert _evaluation is not None
    rows, convert = _rows(pool, name, path)
    report = Report(name)
    return report, collect(rows, convert, _evaluation, report)


def _strata(pool: str, examples: list[Example]) -> dict[str, list[Example]]:
    """Toucan's two configurations get equal room, so neither decides the style."""
    if pool != "toucan":
        return {pool: examples}
    groups: dict[str, list[Example]] = {name: [] for name in toucan.CONFIGS}
    for example in examples:
        groups[example.lineage.config].append(example)
    return groups


def _describe(selected: list[Example]) -> dict[str, Any]:
    facts: dict[str, Any] = {}
    if all(isinstance(example, ImportEnvelope) for example in selected):
        behaviors = Counter(e.behavior for e in selected if isinstance(e, ImportEnvelope))
        facts["behaviors"] = dict(sorted(behaviors.items()))
    else:
        pairs = Counter(
            f"{e.chosen_behavior} over {e.rejected_behavior}"
            for e in selected
            if not isinstance(e, ImportEnvelope)
        )
        facts["preferences"] = dict(sorted(pairs.items()))
    generators = Counter(name for e in selected for name in e.lineage.generators)
    facts["generators"] = dict(sorted(generators.items()))
    for note in ("subset", "user_turns"):
        counts = Counter(e.lineage.notes[note] for e in selected if note in e.lineage.notes)
        if counts:
            facts[note] = dict(sorted(counts.items()))
    return facts


def build_pool(
    pool: str, found: list[tuple[Report, list[Example]]], cap: int, seed: int
) -> tuple[list[Example], Report]:
    total = Report(pool)
    for part, _ in found:
        total.raw += part.raw
        total.reasons.update(part.reasons)
    kept = deduplicate((e for _, examples in found for e in examples), total, seed)
    strata = _strata(pool, kept)
    selected: list[Example] = []
    for name, examples in strata.items():
        share = Report(name, raw=len(examples))
        selected += sample(examples, cap // len(strata), seed, share)
        total.reasons.update(share.reasons)
    total.eligible, total.selected = len(kept), len(selected)
    total.facts = {
        "files": {part.pool: {"raw": part.raw, "refused": part.stages()} for part, _ in found},
        "selected_rows": _describe(selected),
    }
    return selected, total


def build_imports(
    config: ImportConfig, raw: Path, target: Path, root: Path, processes: int = 4
) -> dict[str, Any]:
    """Convert every pool and write the shards, the fixed curve sample and a manifest."""
    pools = {
        name: getattr(config, name)
        for name in ("when2call_train_sft", "when2call_train_pref", "toucan", "xlam")
    }
    jobs = [
        (pool, name, raw / name, digest)
        for pool, settings in pools.items()
        for name, digest in settings.files.items()
    ]
    if target.exists() and any(target.iterdir()):
        raise RuntimeError(f"{target} is not empty; build a new version instead")
    target.mkdir(parents=True, exist_ok=True)
    with workers(processes, _start, (root, config.evaluation)) as run:
        converted = list(run(_convert, jobs))

    files: list[FileEntry] = []
    reports: dict[str, Any] = {}
    repeats: list[dict[str, Any]] = []
    curve: dict[str, Any] | None = None
    for pool, settings in pools.items():
        if settings.excluded:
            reports[pool] = {"excluded": settings.excluded, "stages": dict.fromkeys(STAGES, 0)}
            continue
        parts = [result for job, result in zip(jobs, converted, strict=True) if job[0] == pool]
        selected, report = build_pool(pool, parts, settings.cap, config.seed)
        reports[pool] = report.document()
        repeats += report.repeats
        if not selected:
            continue
        source = selected[0].source
        kind = "import_pairs" if pool.endswith("_pref") else "imports"
        files += write_shards(
            selected, target, kind, source=source, license=selected[0].license, folder=source
        )
        if pool == "when2call_train_sft":
            curve = write_curve(selected, target, config)
    if curve is None:
        raise RuntimeError("when2call_train_sft produced no curve sample")
    evaluation = load_evaluation(root, Path(config.evaluation), sandbox_hash())
    removed = target / REPEATS
    removed.parent.mkdir(parents=True)
    removed.write_text("".join(canonical_json(row) + "\n" for row in repeats), "utf-8")
    manifest = {
        "version": config.version,
        "seed": config.seed,
        "config_sha256": stable_hash(config.model_dump(mode="json")),
        "evaluation": {"suite_id": evaluation.suite_id, "digest": evaluation.digest},
        "duplicates": {
            **DuplicateIndex(config.seed).describe(),
            "path": REPEATS,
            "rows": len(repeats),
            "sha256": file_sha256(removed),
        },
        "pools": reports,
        "curve": curve,
        "files": [entry.model_dump(mode="json") for entry in files],
    }
    write_manifest(target, manifest)
    return manifest


def write_curve(selected: list[Example], target: Path, config: ImportConfig) -> dict[str, Any]:
    """The rows and their order for the M3 comparison of two LoRA implementations."""
    rows = [
        {"example_id": e.example_id, "row_sha256": e.lineage.row_sha256}
        for e in selected[: config.curve_rows]
    ]
    if len(rows) < config.curve_rows:
        raise RuntimeError(f"only {len(rows)} rows are eligible for the curve sample")
    path = target / CURVE
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {"seed": config.seed, "rows": rows}
    path.write_text(json.dumps(document, indent=1) + "\n", "utf-8")
    return {"path": CURVE, "rows": len(rows), "sha256": file_sha256(path)}


def example_problems(example: Example, evaluation: EvaluationIndex) -> list[str]:
    """Rules that every imported row must still satisfy when it is read back."""
    label, found = example.example_id, []
    if example.source not in SOURCES or not example.license:
        found.append(f"{label} has no allowed source or license")
    if not example.lineage.generators or prohibited(example.lineage.generators):
        found.append(f"{label} has an unknown or prohibited generator")
    if resembles_heldout(example):
        found.append(f"{label} resembles the held-out domain")
    if any(evaluation.hits(branch) for branch in example.branches):
        found.append(f"{label} overlaps an evaluation instruction")
    return found


def import_problems(target: Path, manifest: dict[str, Any], evaluation: EvaluationIndex) -> list:
    seen: set[str] = set()

    def inspect(entry: FileEntry, records: list[Any]) -> list[str]:
        found = []
        for example in records:
            if example.example_id in seen:
                found.append(f"{example.example_id} appears twice")
            seen.add(example.example_id)
            found += example_problems(example, evaluation)
        return found

    found = file_problems(target, manifest, inspect, ignore=[CURVE, REPEATS])
    for name, report in manifest["pools"].items():
        if "raw" in report and sum(report["stages"].values()) != report["raw"]:
            found.append(f"{name}: the row accounting does not add up")
    for part in ("curve", "duplicates"):
        path = target / manifest[part]["path"]
        if not path.exists() or file_sha256(path) != manifest[part]["sha256"]:
            found.append(f"{manifest[part]['path']} is missing or changed")
    return found
