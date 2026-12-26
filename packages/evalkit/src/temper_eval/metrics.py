"""Success metrics over verifier outcomes."""

from collections.abc import Sequence


def _require_bools(outcomes: Sequence[bool]) -> None:
    if not outcomes:
        raise ValueError("cannot score an empty outcome vector")
    if any(not isinstance(value, bool) for value in outcomes):
        raise TypeError("outcomes must be booleans")


def success_rate(outcomes: Sequence[bool]) -> float:
    """Share of tasks that passed."""
    _require_bools(outcomes)
    return sum(outcomes) / len(outcomes)


def paired_difference(candidate: Sequence[bool], baseline: Sequence[bool]) -> float:
    """Mean per-task difference. Both vectors must cover the same tasks in the same order."""
    _require_bools(candidate)
    _require_bools(baseline)
    if len(candidate) != len(baseline):
        raise ValueError(f"unpaired vectors: {len(candidate)} and {len(baseline)} outcomes")
    return sum(int(c) - int(b) for c, b in zip(candidate, baseline, strict=True)) / len(candidate)
