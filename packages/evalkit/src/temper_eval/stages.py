"""The release tables: every model at every stage, and every build. Measured, or with a reason."""

import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict

from .metrics import IncompleteResultsError
from .report import scorecard
from .results import ResultStore
from .runner import load_matrix, store_path
from .suites import SuiteFile


class StageRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    stage: Literal["base", "sft", "dpo", "grpo"]
    run_id: str
    matrix: Path
    decision: Path | None = None  # the acceptance record of this stage
    key: str | None = None  # its entry, when the record holds several


COLUMNS = {
    "test_success_at_1": ("test", "success_at_1"),
    "heldout_success_at_1": ("heldout", "success_at_1"),
    "heldout_pass_at_3": ("heldout", "pass_at_3"),
}
EXTERNAL = {"bfcl_v4_subset": "bfcl", "ifeval_strict": "ifeval"}
HEADERS = {
    "test_success_at_1": "Test success@1",
    "heldout_success_at_1": "Heldout success@1",
    "heldout_pass_at_3": "Heldout pass^3",
    "no_call_accuracy": "No-call",
    "bfcl_v4_subset": "BFCL v4 subset",
    "ifeval_strict": "IFEval strict",
}


def load_stages(path: Path) -> list[StageRow]:
    rows = yaml.safe_load(path.read_text("utf-8"))["rows"]
    return [StageRow.model_validate(row) for row in rows]


def acceptance(row: StageRow, root: Path) -> str:
    """The recorded verdict of the stage's own plan. It is never worked out again here."""
    if row.decision is None:
        return "not applicable"
    path = root / row.decision
    if not path.exists():
        return "unmeasured"
    document = json.loads(path.read_text("utf-8"))
    found = document.get(row.key, {}).get("overall") if row.key else document.get("status")
    return found or "unmeasured"


def stage_line(
    row: StageRow, suite: SuiteFile, root: Path, stores: Path, external: Path
) -> dict[str, Any]:
    line: dict[str, Any] = {
        "model": row.model,
        "stage": row.stage,
        "run_id": row.run_id,
        "model_id": None,
        "suite_id": suite.suite_id,
        **dict.fromkeys(HEADERS),
        "acceptance": acceptance(row, root),
        "missing": None,
    }
    reasons = []
    run = next((r for r in load_matrix(root / row.matrix, root) if r.run_id == row.run_id), None)
    if run is None:
        reasons.append("no model has been selected for this stage")
    else:
        line["model_id"] = run.model_id
        path = store_path(stores, run, suite)
        try:
            if not path.exists():
                raise IncompleteResultsError("Temper's own suites have not been scored")
            card = scorecard(run, suite, root, ResultStore(path, run.identity(suite)).rows())
        except IncompleteResultsError as error:
            reasons.append(str(error))
        else:
            for column, (split, metric) in COLUMNS.items():
                line[column] = card["suites"][split][metric]
            line["no_call_accuracy"] = card["suites"]["test"]["no_call_accuracy"]["overall"][
                "value"
            ]
    path = external / f"{row.run_id}.json"
    scores = json.loads(path.read_text("utf-8")) if path.exists() else {}
    for column, name in EXTERNAL.items():
        if name in scores:
            line[column] = scores[name]["value"]
        elif run is not None:
            reasons.append(f"{name} has not been run")
    line["missing"] = "; ".join(reasons) or None
    return line


def write_csv(path: Path, lines: Sequence[Mapping[str, Any]]) -> None:
    """Full precision. Rounding belongs to the text around a table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(lines[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)


def _percent(value: Any) -> str:
    return "–" if value is None else f"{value * 100:.1f}"


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = [f"| {' | '.join(header)} |", f"| {' | '.join('---' for _ in header)} |"]
    return lines + [f"| {' | '.join(row)} |" for row in rows]


def stage_markdown(lines: Sequence[Mapping[str, Any]]) -> str:
    header = ["Model", "Stage", *HEADERS.values(), "Acceptance", "Missing because"]
    rows = [
        [
            line["model"],
            line["stage"],
            *(_percent(line[column]) for column in HEADERS),
            line["acceptance"],
            line["missing"] or "",
        ]
        for line in lines
    ]
    return "\n".join(["Percentages. A dash was not measured.", "", *_table(header, rows)]) + "\n"


def export_markdown(lines: Sequence[Mapping[str, Any]], target: str) -> str:
    header = ["Build", "Split", "n", "Passed", "Reference", "Difference", "95% interval"]
    rows = []
    for line in lines:
        measured = line["difference_points"] is not None
        gap = f"{line['difference_points']:+.2f}" if measured else "–"
        interval = f"{line['low']:+.1f} to {line['high']:+.1f}" if measured else "–"
        passed = "–" if line["passed"] is None else str(line["passed"])
        before = "–" if line["reference_passed"] is None else str(line["reference_passed"])
        verdict = [line["tolerance"], line["reason"] or ""]
        cells = [line["artifact"], line["split"], str(line["tasks"]), passed]
        rows.append([*cells, f"{line['reference']}: {before}", gap, interval, *verdict])
    text = [
        "Percentage points, build minus reference, with paired 95% intervals. AWQ and Q4_K_M may",
        f"lose at most 2 points on each split. Export target: **{target}**.",
        "",
        *_table([*header, "Tolerance", "Reason"], rows),
    ]
    return "\n".join(text) + "\n"
