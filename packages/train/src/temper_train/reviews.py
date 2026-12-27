"""The public side of a human review: IDs, scores and findings, but no text of any completion."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

KEPT = ("prompt_id", "slot", "task_id", "kind", "total", "codes")


class ReviewError(ValueError):
    """The review cannot be written or is not finished."""


def sheet(found: Mapping[str, Any], run: str, trace: str) -> dict[str, Any]:
    """What a reviewer fills in. `trace` says where the private completions are."""

    def rows(name: str) -> list[dict[str, Any]]:
        return [{key: row[key] for key in KEPT} | {"finding": None} for row in found[name]]

    return {
        "run": run,
        "step": found["step"],
        "seed": found["seed"],
        "reviewer": None,
        "private_trace": trace,
        "sampled": rows("sampled"),
        "paid_failures": rows("paid_failures"),
    }


def write_sheet(source: Path, target: Path, run: str, trace: str) -> Path:
    path = target / f"{run}-step-{json.loads(source.read_text('utf-8'))['step']}.json"
    if path.exists():
        raise ReviewError(f"{path} exists; findings are never overwritten")
    document = sheet(json.loads(source.read_text("utf-8")), run, trace)
    target.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1) + "\n", "utf-8")
    return path


def open_findings(path: Path) -> int:
    """How many rows nobody has judged yet."""
    document = json.loads(path.read_text("utf-8"))
    rows = [*document["sampled"], *document["paid_failures"]]
    return sum(not row["finding"] for row in rows) + (not document["reviewer"])
