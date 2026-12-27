"""The checkpoint rule, and gates that are allowed to be missed."""

import json

import pytest
from evalrows import make_row as row
from pydantic import ValidationError
from support import ROOT
from temper_eval.metrics import IncompleteResultsError
from temper_eval.selection import (
    DevScore,
    Parentage,
    Selection,
    choose,
    compare,
    comparison_table,
    dev_score,
    select,
)
from temper_eval.stats import PairingError
from temper_eval.suites import load

SUITE = load(ROOT / "configs/eval/suites.yaml")
PARENT = Parentage(
    base="google/gemma-4-E4B-it",
    base_revision="4" * 40,
    storage="bf16",
    template_sha256="a" * 64,
    vocabulary_sha256="b" * 64,
    adapter_rank=16,
    adapter_alpha=32,
    order_sha256="c" * 64,
    mixture="sft-v1-noxlam",
    training_identity_sha256="d" * 64,
)


def score(step, passed, answers=20, **changes):
    values = {
        "run_id": "sft",
        "step": step,
        "checkpoint_revision": f"rev-{step}",
        "suite_id": "s",
        "passed": passed,
        "tasks": 100,
        "no_call_passed": answers,
        "no_call_tasks": 25,
    }
    return DevScore.model_validate({**values, **changes})


@pytest.mark.parametrize(
    ("scores", "step", "reason"),
    [
        ([score(500, 60), score(1000, 64)], 1000, "dev success@1"),
        ([score(500, 64, 22), score(1000, 64, 20)], 500, "dev no-call accuracy"),
        ([score(500, 64, 20), score(1000, 64, 22)], 1000, "dev no-call accuracy"),
        ([score(1000, 64), score(500, 64)], 500, "earlier step"),
    ],
)
def test_the_rule(scores, step, reason):
    best, decided = choose(scores)
    assert (best.step, decided) == (step, reason)


def test_the_file_alone_reproduces_the_choice(tmp_path):
    scores = [score(1000, 64, 20), score(500, 64, 22), score(250, 50)]
    chosen = select("gemma-4-e4b", PARENT, scores, ["ablation"])
    path = tmp_path / "selection.json"
    path.write_text(json.dumps([chosen.model_dump(mode="json")]), "utf-8")
    loaded = [Selection.model_validate(entry) for entry in json.loads(path.read_text("utf-8"))]
    assert loaded == [chosen]
    assert choose(loaded[0].eligible)[0].checkpoint_revision == chosen.chosen_revision == "rev-500"
    assert "test" not in json.dumps([s.split for s in loaded[0].eligible])

    entry = chosen.model_dump(mode="json")
    with pytest.raises(ValidationError, match="the scores select step 500"):
        Selection.model_validate({**entry, "chosen_step": 1000, "chosen_revision": "rev-1000"})
    entry["eligible"][0]["split"] = "heldout"
    with pytest.raises(ValidationError, match="dev"):
        Selection.model_validate(entry)


def test_unequal_dev_sets_are_not_compared():
    with pytest.raises(IncompleteResultsError, match="same dev tasks"):
        choose([score(500, 60), score(1000, 60, tasks=99)])
    with pytest.raises(IncompleteResultsError, match="scored twice"):
        choose([score(500, 60), score(500, 61)])
    with pytest.raises(IncompleteResultsError, match="no scored checkpoint"):
        choose([])


DEV = SUITE.tasks(ROOT, "dev")


def dev_rows(count=100):
    return [
        row(
            DEV[number].task_id,
            suite="dev",
            suite_id=SUITE.suite_id,
            success=number % 2 == 0,
            call_policy=DEV[number].call_policy,
        )
        for number in range(count)
    ]


def test_a_dev_score_counts_every_task_once():
    found = dev_score(dev_rows(), SUITE, run_id="sft", step=500, revision="r")
    quiet = [i for i, task in enumerate(DEV) if task.call_policy in ("no_call", "clarify")]
    passed = sum(1 for i in quiet if i % 2 == 0)
    assert (found.passed, found.tasks) == (50, 100)
    assert (found.no_call_passed, found.no_call_tasks) == (passed, len(quiet))


def test_dev_selection_refuses_tasks_outside_the_frozen_list():
    rows = dev_rows()
    rows[0] = row("ops/a/1", suite="dev", suite_id=SUITE.suite_id, success=True)
    with pytest.raises(IncompleteResultsError, match="frozen dev tasks"):
        dev_score(rows, SUITE, run_id="sft", step=500, revision="r")


def test_reported_splits_cannot_reach_the_selection():
    leaked = [*dev_rows(), row("ops/b/1", suite="test", suite_id=SUITE.suite_id)]
    with pytest.raises(ValueError, match="only see dev"):
        dev_score(leaked, SUITE, run_id="sft", step=500, revision="r")
    with pytest.raises(IncompleteResultsError, match="99 of 100"):
        dev_score(dev_rows(99), SUITE, run_id="sft", step=500, revision="r")


def results(model, passed):
    """`passed` maps a split to the set of solved task numbers out of its size."""
    return [
        row(f"{split}/t/{n}", suite=split, model_id=model, success=n in solved)
        for split, (size, solved) in passed.items()
        for n in range(size)
    ]


BASE = results("base", {"test": (300, set(range(150))), "heldout": (100, set(range(40)))})


def test_a_clear_gain_meets_every_gate():
    better = {"test": (300, set(range(200))), "heldout": (100, set(range(65)))}
    found = compare(results("sft", better), BASE, {"candidate": 0.80, "base": 0.82})
    assert found["gates"] == {
        "test_gain": "met",
        "heldout_gain": "met",
        "ifeval_kept": "met",  # a drop of exactly two points is allowed
    }
    assert found["overall"] == "met"


def test_a_small_test_gain_stays_inconclusive_beside_a_clear_heldout_gain():
    # Test wins 39 tasks and loses 30: +3 points with an interval that includes zero.
    solved = (set(range(150)) - set(range(30))) | set(range(150, 189))
    mixed = {"test": (300, solved), "heldout": (100, set(range(65)))}
    found = compare(results("sft", mixed), BASE, {"candidate": 0.82, "base": 0.82})
    test = found["splits"]["test"]
    assert test["difference_points"] == pytest.approx(3.0)
    assert test["low"] < 0 < test["high"]
    assert test["conclusion"] == "inconclusive"
    assert found["splits"]["heldout"]["conclusion"] == "gain"
    assert found["gates"]["test_gain"] == "missed"
    assert found["overall"] == "missed"
    table = comparison_table({"sft": found})
    assert "| sft | test | 300 | +3.0 |" in table and "| inconclusive | missed |" in table


def test_ifeval_can_fail_or_be_absent():
    better = {"test": (300, set(range(200))), "heldout": (100, set(range(65)))}
    candidate = results("sft", better)
    failed = compare(candidate, BASE, {"candidate": 0.799, "base": 0.82})
    assert failed["gates"]["ifeval_kept"] == "missed" and failed["overall"] == "missed"
    absent = compare(candidate, BASE, None)
    assert absent["gates"]["ifeval_kept"] == "unmeasured" and absent["overall"] == "unmeasured"


def test_other_tasks_are_not_a_comparison():
    with pytest.raises(PairingError):
        compare(BASE[:-1], BASE, None)


def test_the_command_refuses_a_model_without_results(tmp_path, monkeypatch):
    from temper_eval.cli import app
    from typer.testing import CliRunner

    monkeypatch.chdir(ROOT)
    output = tmp_path / "comparisons.json"
    names = ["--candidate", "base-gemma4-e4b-bf16", "--base", "base-gemma4-31b-fp8"]
    paths = ["--store", str(tmp_path), "--output", str(output)]
    result = CliRunner().invoke(app, ["compare", *names, *paths])
    assert result.exit_code == 1
    assert "has no results" in result.output
    assert not output.exists()
