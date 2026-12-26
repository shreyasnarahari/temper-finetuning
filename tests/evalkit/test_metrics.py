import pytest
from evalrows import make_row
from temper_eval.metrics import (
    IncompleteResultsError,
    call_quality,
    efficiency,
    no_call_accuracy,
    pass_at_3,
    success_at_1,
)


def samples(task, outcomes, seeds=(101, 202, 303)):
    return [
        make_row(task, mode="sampled", slot=slot, seed=seeds[slot], success=outcome == "1")
        for slot, outcome in enumerate(outcomes)
    ]


def test_pass_at_3_needs_all_three():
    rows = samples("a", "110") + samples("b", "111") + samples("c", "000")
    scores = pass_at_3(rows)
    assert scores == {"a": 0.0, "b": 1.0, "c": 0.0}
    assert sum(scores.values()) / len(scores) == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    ("rows", "reason"),
    [
        (samples("a", "11"), "expected 0 to 2"),
        (samples("a", "111") + samples("a", "1"), "twice"),
        (samples("a", "111", seeds=(1, 1, 2)), "reuses a sampling seed"),
        ([*samples("a", "11"), make_row("b", mode="sampled", slot=2, seed=303)], "expected 0 to 2"),
    ],
)
def test_pass_at_3_refuses_incomplete_groups(rows, reason):
    with pytest.raises(IncompleteResultsError, match=reason):
        pass_at_3(rows)


def test_success_at_1_reads_only_greedy_attempts():
    rows = [make_row("a"), make_row("b", success=False), *samples("c", "111")]
    assert success_at_1(rows) == {"a": 1.0, "b": 0.0}
    with pytest.raises(IncompleteResultsError, match="two greedy"):
        success_at_1([make_row("a"), make_row("a")])


def test_no_call_accuracy_keeps_its_slices_apart():
    rows = [
        make_row("a", call_policy="no_call"),
        make_row("b", call_policy="no_call", success=False),
        make_row("c", call_policy="clarify"),
        make_row("d", success=False),
    ]
    rates = no_call_accuracy(rows)
    assert (rates["overall"].count, rates["overall"].total) == (2, 3)
    assert rates["no_call"].value == 0.5
    assert rates["clarify"].value == 1.0
    assert no_call_accuracy([make_row("d")])["clarify"].value is None


def test_call_quality_pools_calls_not_tasks():
    rows = [
        make_row("a", attempted_calls=8, invalid_calls=1, exact_calls=2, eligible_calls=2),
        make_row("b", attempted_calls=2, invalid_calls=2, invented_calls=1, exact_calls=0),
        make_row("c", attempted_calls=0, exact_calls=0, eligible_calls=0),
    ]
    quality = call_quality(rows)
    assert quality["invalid_calls"].value == 0.3
    assert quality["invented_calls"].value == 0.1
    assert (quality["exact_arguments"].count, quality["exact_arguments"].total) == (2, 3)
    assert call_quality([rows[2]])["invalid_calls"].value is None


def test_efficiency_shows_successes_beside_everything():
    rows = [
        make_row("a", steps=3, tokens_out=10),
        make_row("b", steps=12, tokens_out=90, success=False),
    ]
    result = efficiency(rows)
    assert result["all"] == {"n": 2, "extra_steps": 5.5, "tokens_out": 50}
    assert result["successful"] == {"n": 1, "extra_steps": 1, "tokens_out": 10}
    assert efficiency([])["all"]["extra_steps"] is None
