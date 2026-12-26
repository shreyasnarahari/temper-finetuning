"""Paired comparisons on identical task lists."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .results import AttemptRow

RESAMPLES = 10_000


class PairingError(ValueError):
    """Two result sets that must not be compared."""


@dataclass(frozen=True)
class Comparison:
    """Differences in percentage points, candidate minus reference."""

    n: int
    difference: float
    low: float
    high: float
    seed: int
    resamples: int

    @property
    def conclusion(self) -> str:
        if self.low > 0:
            return "gain"
        return "loss" if self.high < 0 else "inconclusive"


def require_comparable(candidate: Sequence[AttemptRow], reference: Sequence[AttemptRow]) -> None:
    """Same suite, same sandbox, same attempts, each exactly once."""
    for label, rows in (("candidate", candidate), ("reference", reference)):
        if not rows:
            raise PairingError(f"the {label} has no results")
        if len({row.key for row in rows}) != len(rows):
            raise PairingError(f"the {label} has duplicate attempts")
        if len({row.model_id for row in rows}) != 1:
            raise PairingError(f"the {label} mixes several models")
    versions = {(row.suite_id, row.sandbox_hash) for row in (*candidate, *reference)}
    if len(versions) != 1:
        raise PairingError(f"mixed suite or sandbox versions: {sorted(versions)}")
    left = {row.key: row.seed for row in candidate}
    right = {row.key: row.seed for row in reference}
    if left.keys() != right.keys():
        missing = sorted(left.keys() ^ right.keys())
        raise PairingError(f"{len(missing)} attempts have no partner, for example {missing[0]}")
    if left != right:
        raise PairingError("sampling seeds differ between the two runs")


def paired_bootstrap(
    candidate: Mapping[str, float],
    reference: Mapping[str, float],
    *,
    seed: int = 20261226,
    resamples: int = RESAMPLES,
) -> Comparison:
    """Resample tasks with replacement. Tasks are joined by ID, so row order cannot matter."""
    if candidate.keys() != reference.keys():
        missing = sorted(candidate.keys() ^ reference.keys())
        raise PairingError(f"{len(missing)} tasks have no partner, for example {missing[0]}")
    if not candidate:
        raise PairingError("there is nothing to compare")
    tasks = sorted(candidate)
    differences = np.array([candidate[task] - reference[task] for task in tasks])
    generator = np.random.default_rng(seed)
    picks = generator.integers(0, len(tasks), size=(resamples, len(tasks)))
    means = differences[picks].mean(axis=1) * 100
    low, high = np.percentile(means, [2.5, 97.5])
    return Comparison(
        n=len(tasks),
        difference=float(differences.mean() * 100),
        low=float(low),
        high=float(high),
        seed=seed,
        resamples=resamples,
    )
