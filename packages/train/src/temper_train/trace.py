"""Compare per-update traces from interrupted and uninterrupted runs."""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

Row = dict[str, Any]


class TraceError(ValueError):
    """A trace has missing, repeated or unexpected updates."""


def read_trace(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]


def index_updates(rows: Sequence[Row], first: int, last: int, label: str) -> dict[int, Row]:
    """Key rows by update and require exactly the updates first..last."""
    seen: dict[int, Row] = {}
    for row in rows:
        if row["update"] in seen:
            raise TraceError(f"{label}: update {row['update']} appears more than once")
        seen[row["update"]] = row
    expected = set(range(first, last + 1))
    missing, extra = sorted(expected - seen.keys()), sorted(seen.keys() - expected)
    if missing or extra:
        raise TraceError(f"{label}: missing updates {missing}, unexpected updates {extra}")
    return seen


@dataclass(frozen=True)
class Comparison:
    first: int
    last: int
    tolerance: float
    errors: dict[int, float]
    worst_step: int
    max_error: float
    first_divergence: int | None
    first_input_mismatch: int | None
    first_lr_mismatch: int | None

    @property
    def passed(self) -> bool:
        return (
            self.max_error <= self.tolerance
            and self.first_input_mismatch is None
            and self.first_lr_mismatch is None
        )

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "passed": self.passed}


def compare(
    reference: Sequence[Row],
    candidate: Sequence[Row],
    *,
    first: int,
    last: int,
    tolerance: float = 1e-4,
) -> Comparison:
    """Compare losses, input IDs and learning rates over the updates first..last.

    The reference may hold more updates. The candidate must hold exactly this range.
    """
    window = [row for row in reference if first <= row["update"] <= last]
    left = index_updates(window, first, last, "reference")
    right = index_updates(candidate, first, last, "candidate")
    steps = range(first, last + 1)
    errors = {step: abs(left[step]["loss"] - right[step]["loss"]) for step in steps}
    worst = max(steps, key=lambda step: errors[step])

    def first_where(predicate: Any) -> int | None:
        return next((step for step in steps if predicate(step)), None)

    return Comparison(
        first=first,
        last=last,
        tolerance=tolerance,
        errors=errors,
        worst_step=worst,
        max_error=errors[worst],
        first_divergence=first_where(lambda s: errors[s] > tolerance),
        first_input_mismatch=first_where(lambda s: left[s]["input_ids"] != right[s]["input_ids"]),
        first_lr_mismatch=first_where(lambda s: left[s]["lr"] != right[s]["lr"]),
    )
