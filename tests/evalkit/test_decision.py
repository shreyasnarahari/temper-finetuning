"""05F: a decision holds its own numbers, and cannot say more than they do."""

import json

import pytest
from evalrows import make_row
from pydantic import ValidationError
from temper_eval.decision import GATES, Decision, decide, stop_early
from temper_eval.metrics import IncompleteResultsError
from temper_eval.selection import DevScore

TASKS = 100


def rows(model, greedy, sampled):
    """`greedy` and `sampled` give the passed tasks per split; a task needs all three samples."""
    found = []
    for split in ("test", "heldout"):
        for number in range(TASKS):
            common = {"suite": split, "model_id": model}
            name = f"ops/{split}/{number}"
            found.append(make_row(name, success=number < greedy[split], **common))
            for slot in range(3):
                passed = number < sampled[split] or slot == 0
                options = {"mode": "sampled", "slot": slot, "seed": 100 + slot, "success": passed}
                found.append(make_row(name, **options, **common))
    return found


def score(step, passed, **changes):
    values = {
        "run_id": "new",
        "step": step,
        "checkpoint_revision": f"r{step}",
        "suite_id": "s",
        "passed": passed,
        "tasks": 100,
        "no_call_passed": 20,
        "no_call_tasks": 25,
    }
    return DevScore.model_validate({**values, **changes})


PARENT = rows("sft", {"test": 60, "heldout": 40}, {"test": 50, "heldout": 30})


def decided(stage, greedy, sampled):
    return decide(
        stage,
        parent_run="sft",
        candidate_run="new",
        dev_scores=[score(94, 61), score(188, 64)],
        candidate=rows("new", greedy, sampled),
        parent=PARENT,
        stopped_because="the schedule ended",
        costs={"gpu_hours": 2.0, "usd": 1.6},
    )


@pytest.mark.parametrize(
    ("greedy", "sampled", "status"),
    [
        ({"test": 60, "heldout": 40}, {"test": 50, "heldout": 45}, "met"),
        ({"test": 59, "heldout": 60}, {"test": 60, "heldout": 45}, "missed"),  # lower test success
        ({"test": 65, "heldout": 60}, {"test": 60, "heldout": 32}, "missed"),  # interval has zero
    ],
)
def test_dpo_needs_reliability_and_must_not_cost_success(greedy, sampled, status):
    found = decided("dpo", greedy, sampled)
    assert found.status == status and found.selected_step == 188
    first, second = found.differences[:2]
    assert (first.metric, first.split) == ("pass_at_3", "heldout")
    assert (first.parent_passed, first.candidate_passed) == (30, sampled["heldout"])
    assert (second.metric, second.split) == ("success_at_1", "test")
    assert len(found.differences) == 4 and "SFT adapter must not" in found.adapters


def test_grpo_is_judged_by_heldout_success_alone():
    better = decided("grpo", {"test": 50, "heldout": 55}, {"test": 50, "heldout": 20})
    assert better.status == "met", "the other metrics are reported, not gated"
    assert [d.gate for d in better.differences] == ["interval_above_zero", None, None, None]
    same = decided("grpo", {"test": 99, "heldout": 41}, {"test": 99, "heldout": 99})
    assert same.status == "missed" and same.differences[0].met is False


def test_a_file_that_claims_more_than_its_numbers_cannot_be_loaded():
    missed = decided("grpo", {"test": 60, "heldout": 41}, {"test": 50, "heldout": 30})
    document = json.loads(missed.model_dump_json())
    assert Decision.model_validate(document) == missed
    for change, reason in (
        ({"status": "met"}, "status does not follow"),
        ({"suite_id": "other"}, "another suite"),
        ({"selected_step": 94}, "select step 188"),
        ({"differences": document["differences"][1:]}, "the gates of grpo"),
    ):
        with pytest.raises(ValidationError, match=reason):
            Decision.model_validate(document | change)
    document["differences"][0]["met"] = True
    with pytest.raises(ValidationError, match="does not follow from its interval"):
        Decision.model_validate(document)


def test_decide_refuses_scores_from_another_run_or_checkpoint():
    candidate = rows("new", {"test": 60, "heldout": 55}, {"test": 50, "heldout": 45})
    with pytest.raises(IncompleteResultsError, match="not the candidate"):
        decide(
            "grpo",
            parent_run="sft",
            candidate_run="other",
            dev_scores=[score(94, 61), score(188, 64)],
            candidate=candidate,
            parent=PARENT,
            stopped_because="the schedule ended",
            costs={"gpu_hours": 2.0, "usd": 1.6},
        )
    with pytest.raises(IncompleteResultsError, match="selected checkpoint"):
        decide(
            "grpo",
            parent_run="sft",
            candidate_run="new",
            candidate_revision="a" * 40,
            dev_scores=[score(94, 61), score(188, 64)],
            candidate=candidate,
            parent=PARENT,
            stopped_because="the schedule ended",
            costs={"gpu_hours": 2.0, "usd": 1.6},
        )


def test_the_gates_were_fixed_in_advance():
    assert set(GATES) == {"dpo", "grpo"}
    assert all(split in ("test", "heldout") for gates in GATES.values() for _, split, _ in gates)


@pytest.mark.parametrize(
    ("midpoint", "later", "stop"),
    [(60, 60, True), (61, 58, False), (59, 62, False), (50, 55, True)],
)
def test_step_600_stops_only_when_neither_score_beats_the_parent(midpoint, later, stop):
    found = stop_early(score(1, 60), [score(600, later), score(400, midpoint)])
    assert found.stop is stop and found.passed == {400: midpoint, 600: later}


def test_the_stop_rule_sees_only_complete_dev_scores():
    with pytest.raises(IncompleteResultsError, match="midpoint and the step-600"):
        stop_early(score(1, 60), [score(400, 61)])
    with pytest.raises(IncompleteResultsError, match="different dev tasks"):
        stop_early(score(1, 60), [score(400, 61), score(600, 61, tasks=99)])


def test_dev_selection_must_use_the_reported_suite():
    with pytest.raises(IncompleteResultsError, match="another evaluation suite"):
        decide(
            "dpo",
            parent_run="sft",
            candidate_run="new",
            dev_scores=[score(94, 61, suite_id="previous")],
            candidate=rows("new", {"test": 60, "heldout": 55}, {"test": 50, "heldout": 45}),
            parent=PARENT,
            stopped_because="finished",
            costs={},
        )
