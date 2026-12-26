"""Alignment and the paired bootstrap."""

import random

import pytest
from evalrows import make_row
from temper_eval.stats import PairingError, paired_bootstrap, require_comparable

REFERENCE = {"a": 1.0, "b": 0.0, "c": 1.0, "d": 0.0}
CANDIDATE = {"a": 1.0, "b": 1.0, "c": 0.0, "d": 1.0}


def test_the_documented_example():
    result = paired_bootstrap(CANDIDATE, REFERENCE)
    assert (result.n, result.difference) == (4, 25.0)
    assert result.low <= 0 <= result.high
    assert result.conclusion == "inconclusive"
    assert (result.resamples, result.seed) == (10_000, 20261226)


def test_identical_models_differ_by_exactly_nothing():
    result = paired_bootstrap(REFERENCE, REFERENCE)
    assert (result.difference, result.low, result.high) == (0, 0, 0)
    assert result.conclusion == "inconclusive"


def test_a_uniform_win_is_certain():
    ones, zeros = dict.fromkeys(REFERENCE, 1.0), dict.fromkeys(REFERENCE, 0.0)
    result = paired_bootstrap(ones, zeros)
    assert (result.low, result.high, result.conclusion) == (100, 100, "gain")
    assert paired_bootstrap(zeros, ones).conclusion == "loss"


def test_row_order_does_not_matter():
    items = list(CANDIDATE.items())
    for seed in range(5):
        random.Random(seed).shuffle(items)
        assert paired_bootstrap(dict(items), REFERENCE) == paired_bootstrap(CANDIDATE, REFERENCE)


def test_a_missing_task_is_refused_even_when_lengths_match():
    without = {key: value for key, value in REFERENCE.items() if key != "b"}
    with pytest.raises(PairingError, match="b"):
        paired_bootstrap(CANDIDATE, without)
    with pytest.raises(PairingError, match="2 tasks"):
        paired_bootstrap(CANDIDATE, {**without, "e": 0.0})
    with pytest.raises(PairingError, match="nothing"):
        paired_bootstrap({}, {})


def test_the_interval_covers_a_known_effect():
    """100 tasks, 30 wins and 10 losses: 20 points, with a standard error close to 6."""
    tasks = [f"t{i}" for i in range(100)]
    reference = {t: float(i < 10) for i, t in enumerate(tasks)}
    candidate = {t: float(10 <= i < 40) for i, t in enumerate(tasks)}
    result = paired_bootstrap(candidate, reference)
    assert result.difference == pytest.approx(20)
    assert result.low == pytest.approx(8, abs=1.5)
    assert result.high == pytest.approx(32, abs=1.5)
    assert result.conclusion == "gain"


def rows(model, count=3, **changes):
    return [make_row(f"ops/flag_value/{i}", model_id=model, **changes) for i in range(count)]


def test_comparable_runs_are_accepted():
    require_comparable(rows("m1"), list(reversed(rows("m2"))))


@pytest.mark.parametrize(
    ("candidate", "reference", "reason"),
    [
        (rows("a") + rows("a", 1), rows("b"), "duplicate"),
        (rows("a", 2), rows("b"), "no partner"),
        (rows("a") + rows("x", 1, mode="sampled"), rows("b"), "several models"),
        (rows("a"), rows("b", suite_id="other"), "mixed suite"),
        (rows("a"), rows("b", sandbox_hash="other"), "mixed suite"),
        (rows("a", seed=1), rows("b", seed=2), "seeds differ"),
        ([], rows("b"), "no results"),
    ],
)
def test_runs_that_must_not_be_compared(candidate, reference, reason):
    with pytest.raises(PairingError, match=reason):
        require_comparable(candidate, reference)
