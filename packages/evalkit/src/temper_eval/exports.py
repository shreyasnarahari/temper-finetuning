"""Fourteen builds on the same frozen tasks: what is missing, and what quantization costs.

Every build is compared with the best build of the same model that fits on a 48 GB card. AWQ and
Q4_K_M may lose at most 2 percentage points, on the test and on the held-out split separately. The
rule counts tasks, so no rounding can decide it.
"""

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from temper_engine.parsers import Family

from .metrics import (
    IncompleteResultsError,
    call_quality,
    efficiency,
    no_call_accuracy,
    success_at_1,
)
from .results import AttemptRow, ResultStore
from .runner import REPORTED, Checkpoint, ModelRun, store_path
from .stats import paired_bootstrap, require_comparable
from .suites import SuiteFile

TOLERANCE_POINTS = 2
GATED = ("awq", "q4_k_m")
Precision = Literal["bf16", "fp8", "awq", "q8_0", "q4_k_m"]
Status = Literal["met", "missed", "incomplete"]
ResultKey = tuple[str, str, str]  # artifact, split, task


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ExportRow(_Record):
    run_id: str
    base_model: str
    family: Family
    precision: Precision
    reference: str
    tokenizer_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    serve_job: str


class Grid(_Record):
    """configs/eval/exports.yaml. Revisions are not in it: they come from the staged builds."""

    staged: Path
    runs: tuple[ExportRow, ...]

    @model_validator(mode="after")
    def _references_exist(self) -> "Grid":
        known = {row.run_id: row for row in self.runs}
        if len(known) != len(self.runs):
            raise ValueError("run IDs must be unique")
        for row in self.runs:
            reference = known.get(row.reference)
            if reference is None or reference.base_model != row.base_model:
                raise ValueError(f"{row.run_id} needs a reference build of its own model")
        return self


def load_grid(path: Path) -> Grid:
    return Grid.model_validate(yaml.safe_load(path.read_text("utf-8")))


def model_run(row: ExportRow, pin: Mapping[str, Any]) -> ModelRun:
    lineage = pin.get("lineage") or {}
    checkpoints = tuple(Checkpoint.model_validate(a) for a in lineage.get("adapters", []))
    origin = None
    if checkpoints:
        base = lineage["base"]
        origin = f"{base['repository']}@{base['revision']}"
        if base["revision"] != row.tokenizer_revision:
            raise ValueError(f"{row.run_id} was built on another base revision")
        if row.precision == "bf16":
            last = checkpoints[-1]
            parents = pin.get("parent_sha256", {})
            if (
                not parents.get(origin)
                or parents.get(f"{last.stage}/{last.run}") != last.adapter_sha256
            ):
                raise ValueError(f"{row.run_id} has inconsistent merge parents")
    return ModelRun(
        run_id=row.run_id,
        origin=origin,
        checkpoints=checkpoints,
        stage="export",
        model=pin["repository"],
        revision=pin["revision"],
        tokenizer_revision=row.tokenizer_revision,
        family=row.family,
        precision=row.precision,
        serve_job=row.serve_job,
    )


def _pins(grid: Grid, root: Path) -> dict[str, dict[str, Any]]:
    path = root / grid.staged
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def staged_runs(grid: Grid, root: Path) -> dict[str, ModelRun]:
    """Only builds that have a staged revision can be scored."""
    pins = {name: pin for name, pin in _pins(grid, root).items() if _state(pin) != "unavailable"}
    return {row.run_id: model_run(row, pins[row.run_id]) for row in grid.runs if row.run_id in pins}


def _state(pin: Mapping[str, Any]) -> str:
    return pin.get("status", "staged")


def unavailable(grid: Grid, root: Path) -> dict[str, str]:
    """Builds that cannot exist, with the reason that was written down for each."""
    pins = _pins(grid, root).items()
    return {name: pin["reason"] for name, pin in pins if _state(pin) == "unavailable"}


# Completeness


def required_keys(grid: Grid, suite: SuiteFile, root: Path) -> set[ResultKey]:
    tasks = {name: [task.task_id for task in suite.tasks(root, name)] for name in REPORTED}
    return {
        (row.run_id, split, task)
        for row in grid.runs
        for split in REPORTED
        for task in tasks[split]
    }


def unique(rows: Iterable[AttemptRow]) -> list[AttemptRow]:
    """One greedy row per task. Two different results for one task are never merged silently."""
    found: dict[tuple[str, str], AttemptRow] = {}
    for row in rows:
        if row.mode != "greedy" or row.suite not in REPORTED:
            continue
        key = (row.suite, row.task_id)
        if found.setdefault(key, row) != row:
            raise IncompleteResultsError(f"{row.task_id} has two different results for one build")
    return [found[key] for key in sorted(found)]


def missing_keys(
    grid: Grid, suite: SuiteFile, root: Path, results: Mapping[str, Sequence[AttemptRow]]
) -> dict[str, list[ResultKey]]:
    """What still has to be scored, per build."""
    present = {
        (name, row.suite, row.task_id) for name, rows in results.items() for row in unique(rows)
    }
    wanted = required_keys(grid, suite, root)
    if strangers := present - wanted:
        raise IncompleteResultsError(f"{min(strangers)} is not part of the matrix")
    absent = sorted(wanted - present)
    return {row.run_id: [key for key in absent if key[0] == row.run_id] for row in grid.runs}


# Tolerance


def within_tolerance(candidate: int, reference: int, tasks: int) -> bool:
    """At most two percentage points fewer successes. A gain always passes."""
    return 100 * (candidate - reference) >= -TOLERANCE_POINTS * tasks


@dataclass(frozen=True)
class Gap:
    tasks: int
    candidate_passed: int
    reference_passed: int
    points: float
    low: float
    high: float
    seed: int
    resamples: int
    changed: tuple[dict[str, Any], ...]

    @property
    def status(self) -> Status:
        kept = within_tolerance(self.candidate_passed, self.reference_passed, self.tasks)
        return "met" if kept else "missed"


def gap(
    candidate: Sequence[AttemptRow], reference: Sequence[AttemptRow], tasks: int, seed: int
) -> Gap:
    """Paired by task ID. Equal totals over different tasks are refused."""
    require_comparable(candidate, reference)
    if len(candidate) != tasks:
        raise IncompleteResultsError(f"{len(candidate)} of {tasks} tasks were scored")
    pair = [success_at_1(rows) for rows in (candidate, reference)]
    found = paired_bootstrap(*pair, seed=seed)
    before = {row.task_id: row for row in reference}
    changed = tuple(
        {
            "task_id": row.task_id,
            "candidate": row.success,
            "reference": before[row.task_id].success,
            "termination": row.termination,
            "failed_checks": row.failed_checks,
            "parse_errors": row.parse_errors,
            "candidate_trajectory": row.traj_id,
            "reference_trajectory": before[row.task_id].traj_id,
        }
        for row in sorted(candidate, key=lambda row: row.task_id)
        if row.success != before[row.task_id].success
    )
    passed = [int(sum(outcomes.values())) for outcomes in pair]
    return Gap(
        found.n,
        *passed,
        found.difference,
        found.low,
        found.high,
        found.seed,
        found.resamples,
        changed,
    )


# Tables


def _facts(rows: Sequence[AttemptRow]) -> dict[str, Any]:
    answers, quality = no_call_accuracy(rows)["overall"], call_quality(rows)["invalid_calls"]
    steps = efficiency(rows)["successful"]["extra_steps"]
    return {
        "passed": sum(row.success for row in rows),
        "success_at_1": sum(row.success for row in rows) / len(rows),
        "no_call_passed": answers.count,
        "no_call_tasks": answers.total,
        "invalid_calls": quality.count,
        "attempted_calls": quality.total,
        "extra_steps": steps,
    }


FACTS = (
    *("passed", "success_at_1", "no_call_passed", "no_call_tasks", "invalid_calls"),
    *("attempted_calls", "extra_steps"),
)
GAPS = ("reference_passed", "difference_points", "low", "high", "seed", "resamples")


def table(
    grid: Grid,
    suite: SuiteFile,
    root: Path,
    results: Mapping[str, Sequence[AttemptRow]],
    runs: Mapping[str, ModelRun],
    seed: int = 20261226,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """28 rows, one per build and split, and every changed outcome. Gaps carry their reason."""
    missing, gone = missing_keys(grid, suite, root, results), unavailable(grid, root)
    lines, regressions = [], {}
    for row in grid.runs:
        for split in REPORTED:
            tasks = suite.suites[split].count
            line: dict[str, Any] = {
                "artifact": row.run_id,
                "model": row.base_model,
                "precision": row.precision,
                "reference": row.reference,
                "split": split,
                "tasks": tasks,
                "suite_id": suite.suite_id,
                "revision": runs[row.run_id].revision if row.run_id in runs else None,
                **dict.fromkeys((*FACTS, *GAPS)),
                "tolerance": "incomplete" if row.precision in GATED else "not required",
                "reason": None,
            }
            absent = sum(key[1] == split for key in missing[row.run_id])
            rows = _split(results, row.run_id, split)
            if absent:
                if row.run_id in gone:
                    line["reason"] = f"unavailable: {gone[row.run_id]}"
                elif row.run_id not in runs:
                    line["reason"] = "not staged"
                else:
                    line["reason"] = f"{absent} of {tasks} tasks not scored"
                lines.append(line)
                continue
            line |= _facts(rows)
            if any(key[1] == split for key in missing[row.reference]):
                line["reason"] = f"the reference {row.reference} is incomplete"
                lines.append(line)
                continue
            found = gap(rows, _split(results, row.reference, split), tasks, seed)
            line |= {
                "reference_passed": found.reference_passed,
                "difference_points": found.points,
                "low": found.low,
                "high": found.high,
                "seed": found.seed,
                "resamples": found.resamples,
            }
            if row.precision in GATED:
                line["tolerance"] = found.status
            if found.changed:
                regressions[f"{row.run_id}/{split}"] = list(found.changed)
            lines.append(line)
    return lines, regressions


def _split(results: Mapping[str, Sequence[AttemptRow]], name: str, split: str) -> list[AttemptRow]:
    return [row for row in unique(results.get(name, ())) if row.suite == split]


def decisions(lines: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The twelve required verdicts: three models, two 4-bit formats, two splits."""
    keys = ("artifact", "reference", "split", "tasks", "passed", "reference_passed")
    keys += ("difference_points", "low", "high", "tolerance", "reason")
    return [{k: line[k] for k in keys} for line in lines if line["precision"] in GATED]


def target_status(found: Sequence[Mapping[str, Any]]) -> Status:
    """The export target holds only when all required comparisons exist and pass."""
    counts = Counter(row["tolerance"] for row in found)
    if counts["missed"]:
        return "missed"
    return "incomplete" if counts["incomplete"] or len(found) != 12 else "met"


def read_results(
    runs: Mapping[str, ModelRun], suite: SuiteFile, stores: Path
) -> dict[str, list[AttemptRow]]:
    found = {}
    for name, run in runs.items():
        path = store_path(stores, run, suite)
        if path.exists():
            found[name] = ResultStore(path, run.identity(suite)).rows()
    return found
