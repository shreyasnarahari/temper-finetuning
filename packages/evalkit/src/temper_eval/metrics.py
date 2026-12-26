"""Scores over attempt rows. Every rate carries its denominator."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import fmean

from .results import AttemptRow

SAMPLES = 3


class IncompleteResultsError(ValueError):
    """Attempts are missing, repeated or mixed. No number may be reported."""


@dataclass(frozen=True)
class Rate:
    """A share, or None when nothing was eligible."""

    count: int
    total: int

    @property
    def value(self) -> float | None:
        return self.count / self.total if self.total else None


def success_rate(outcomes: Sequence[bool]) -> float:
    """Share of tasks that passed."""
    if not outcomes:
        raise ValueError("cannot score an empty outcome vector")
    if any(not isinstance(value, bool) for value in outcomes):
        raise TypeError("outcomes must be booleans")
    return sum(outcomes) / len(outcomes)


def success_at_1(rows: Iterable[AttemptRow]) -> dict[str, float]:
    """One greedy outcome per task."""
    outcomes: dict[str, float] = {}
    for row in rows:
        if row.mode != "greedy":
            continue
        if row.task_id in outcomes:
            raise IncompleteResultsError(f"{row.task_id} has two greedy attempts")
        outcomes[row.task_id] = float(row.success)
    return outcomes


def pass_at_3(rows: Iterable[AttemptRow]) -> dict[str, float]:
    """1 for a task only when all three sampled attempts passed."""
    grouped: dict[str, dict[int, AttemptRow]] = defaultdict(dict)
    for row in rows:
        if row.mode != "sampled":
            continue
        if row.slot in grouped[row.task_id]:
            raise IncompleteResultsError(f"{row.task_id} has slot {row.slot} twice")
        grouped[row.task_id][row.slot] = row
    for task_id, slots in grouped.items():
        if set(slots) != set(range(SAMPLES)):
            raise IncompleteResultsError(f"{task_id} has slots {sorted(slots)}, expected 0 to 2")
        if len({row.seed for row in slots.values()}) != SAMPLES:
            raise IncompleteResultsError(f"{task_id} reuses a sampling seed")
    return {
        task_id: float(all(row.success for row in slots.values()))
        for task_id, slots in grouped.items()
    }


def no_call_accuracy(rows: Iterable[AttemptRow]) -> dict[str, Rate]:
    """Greedy success on tasks that must be answered or clarified without a tool."""
    greedy = [row for row in rows if row.mode == "greedy"]

    def rate(*policies: str) -> Rate:
        eligible = [row for row in greedy if row.call_policy in policies]
        return Rate(sum(row.success for row in eligible), len(eligible))

    return {
        "overall": rate("no_call", "clarify"),
        "no_call": rate("no_call"),
        "clarify": rate("clarify"),
    }


def call_quality(rows: Iterable[AttemptRow]) -> dict[str, Rate]:
    rows = list(rows)
    attempted = sum(row.attempted_calls for row in rows)
    return {
        "invalid_calls": Rate(sum(row.invalid_calls for row in rows), attempted),
        "invented_calls": Rate(sum(row.invented_calls for row in rows), attempted),
        "exact_arguments": Rate(
            sum(row.exact_calls for row in rows), sum(row.eligible_calls for row in rows)
        ),
    }


def efficiency(rows: Iterable[AttemptRow]) -> dict[str, dict[str, float | int | None]]:
    """Extra steps and generated tokens, for all attempts and for successful ones."""

    def describe(selected: list[AttemptRow]) -> dict[str, float | int | None]:
        return {
            "n": len(selected),
            "extra_steps": fmean(r.steps - r.optimal_steps for r in selected) if selected else None,
            "tokens_out": fmean(r.tokens_out for r in selected) if selected else None,
        }

    rows = list(rows)
    return {"all": describe(rows), "successful": describe([r for r in rows if r.success])}
