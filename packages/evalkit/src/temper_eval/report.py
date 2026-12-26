"""Scorecards. A card is written only when every required attempt exists."""

from collections import Counter
from pathlib import Path
from statistics import fmean
from typing import Any

from temper_sandbox.domains import load_domain

from .metrics import (
    IncompleteResultsError,
    Rate,
    call_quality,
    efficiency,
    no_call_accuracy,
    pass_at_3,
    success_at_1,
)
from .results import AttemptRow, ResultStore
from .runner import REPORTED, ModelRun, required
from .suites import SuiteFile


def _rate(rate: Rate) -> dict[str, Any]:
    return {"value": rate.value, "count": rate.count, "total": rate.total}


def scorecard(
    run: ModelRun, suite: SuiteFile, root: Path, rows: list[AttemptRow]
) -> dict[str, Any]:
    wanted = required(suite, root, REPORTED)
    present = Counter(row.key for row in rows if row.suite in REPORTED)
    missing = sorted(wanted.keys() - present.keys())
    extra = sorted(present.keys() - wanted.keys())
    repeated = sorted(key for key, count in present.items() if count > 1)
    if missing or extra or repeated:
        raise IncompleteResultsError(
            f"{run.run_id}: {len(missing)} attempts missing, {len(extra)} unexpected and "
            f"{len(repeated)} repeated out of {len(wanted)}"
            + (f"; first missing {missing[0]}" if missing else "")
        )
    foreign = {(r.suite_id, r.sandbox_hash, r.model_id) for r in rows}
    if foreign != {(suite.suite_id, suite.sandbox_hash, run.model_id)}:
        raise IncompleteResultsError(f"{run.run_id}: rows come from other versions: {foreign}")
    suites = {}
    for name in REPORTED:
        selected = [row for row in rows if row.suite == name]
        greedy = [row for row in selected if row.mode == "greedy"]
        suites[name] = {
            "n": len(greedy),
            "success_at_1": fmean(success_at_1(selected).values()),
            "pass_at_3": fmean(pass_at_3(selected).values()),
            "no_call_accuracy": {k: _rate(v) for k, v in no_call_accuracy(selected).items()},
            "call_quality": {k: _rate(v) for k, v in call_quality(greedy).items()},
            "efficiency": efficiency(greedy),
        }
    return {
        **run.identity(suite),
        "stage": run.stage,
        "attempts": len(wanted),
        "sample_seeds": suite.protocol["sample_seeds"],
        "suites": suites,
    }


def failures(rows: list[AttemptRow]) -> list[dict[str, Any]]:
    """A compact ledger that points at the stored transcripts."""
    return [
        {
            "task_id": row.task_id,
            "mode": row.mode,
            "slot": row.slot,
            "termination": row.termination,
            "failed_checks": row.failed_checks,
            "violations": row.violations,
            "parse_errors": row.parse_errors,
            "traj_id": row.traj_id,
        }
        for row in rows
        if not row.success
    ]


def difficulty(rows: list[AttemptRow]) -> dict[str, Any]:
    """Pilot success by domain and by template kind, with the templates that everyone would pass."""
    groups: dict[str, dict[str, list[bool]]] = {"domain": {}, "kind": {}, "template": {}}
    for row in rows:
        domain, template, _ = row.task_id.split("/")
        kind = load_domain(domain).templates[template].kind
        for group, key in (
            ("domain", domain),
            ("kind", kind),
            ("template", f"{domain}/{template}"),
        ):
            groups[group].setdefault(key, []).append(row.success)

    def rates(group: str) -> dict[str, dict[str, int]]:
        found = sorted(groups[group].items())
        return {key: {"passed": sum(values), "n": len(values)} for key, values in found}

    return {
        "n": len(rows),
        "passed": sum(row.success for row in rows),
        "by_domain": rates("domain"),
        "by_kind": rates("kind"),
        "failed_templates": sorted(k for k, v in groups["template"].items() if not all(v)),
    }


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}"


def markdown(cards: list[dict[str, Any]], suite: SuiteFile) -> str:
    seeds = ", ".join(str(seed) for seed in suite.protocol["sample_seeds"])
    lines = [
        f"Suite `{suite.suite_id}` ({suite.status}), sandbox `{suite.sandbox_hash[:12]}`, "
        f"sampling seeds {seeds}. Values are percentages.",
        "",
        "| Run | Suite | n | success@1 | pass^3 | No-call | Invalid calls | Exact arguments |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for card in cards:
        for name, row in card["suites"].items():
            quality = row["call_quality"]
            cells = [
                card["run_id"],
                name,
                str(row["n"]),
                _percent(row["success_at_1"]),
                _percent(row["pass_at_3"]),
                _percent(row["no_call_accuracy"]["overall"]["value"]),
                _percent(quality["invalid_calls"]["value"]),
                _percent(quality["exact_arguments"]["value"]),
            ]
            lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def collect(runs: list[ModelRun], suite: SuiteFile, root: Path, stores: Path) -> list[dict]:
    from .runner import store_path

    cards = []
    for run in runs:
        path = store_path(stores, run, suite)
        if not path.exists():
            raise IncompleteResultsError(f"{run.run_id} has no results for {suite.suite_id}")
        rows = ResultStore(path, run.identity(suite)).rows()
        cards.append(scorecard(run, suite, root, rows))
    return cards
