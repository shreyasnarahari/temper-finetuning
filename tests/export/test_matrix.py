"""The 14 builds on the frozen task lists, and the tolerance rule in whole tasks."""

import json
import shutil

import pytest
from evalrows import make_row
from exportkit import ROOT
from temper_eval.exports import (
    Grid,
    decisions,
    gap,
    load_grid,
    missing_keys,
    required_keys,
    staged_runs,
    table,
    target_status,
    unique,
    within_tolerance,
)
from temper_eval.metrics import IncompleteResultsError
from temper_eval.runner import REPORTED, load_matrix, required, store_path
from temper_eval.stats import PairingError
from temper_eval.suites import load

GRID = load_grid(ROOT / "configs/eval/exports.yaml")
SUITE = load(ROOT / "configs/eval/suites.yaml")
TASKS = {name: [task.task_id for task in SUITE.tasks(ROOT, name)] for name in REPORTED}


def rows(artifact, failed=0, split=None, suite_id="s"):
    """Greedy rows of one build. The first `failed` tasks of each split fail."""
    return [
        make_row(
            task,
            suite=name,
            suite_id=suite_id,
            model_id=artifact,
            traj_id=f"{artifact}/{task}",
            success=number >= failed,
        )
        for name in ([split] if split else REPORTED)
        for number, task in enumerate(TASKS[name])
    ]


def everything(**failed):
    return {row.run_id: rows(row.run_id, failed.get(row.run_id, 20)) for row in GRID.runs}


PINS = {
    row.run_id: {"repository": "org/x", "revision": f"{number:x}" * 40, "sha256": "0" * 64}
    for number, row in enumerate(GRID.runs, 1)
}


@pytest.fixture
def runs(tmp_path):
    path = tmp_path / GRID.staged
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(PINS))
    return staged_runs(GRID, tmp_path)


def test_the_matrix_has_every_required_key():
    keys = required_keys(GRID, SUITE, ROOT)
    assert len(GRID.runs) == 14
    assert sum(key[1] == "test" for key in keys) == 4200
    assert sum(key[1] == "heldout" for key in keys) == 1400
    assert len(required(SUITE, ROOT, REPORTED, greedy_only=True)) == 400
    assert len(required(SUITE, ROOT, REPORTED)) == 1600


def test_only_missing_results_are_scored_again():
    results = everything()
    del results["e4-awq"]
    results["m14-q4"] = results["m14-q4"][:-3]
    absent = missing_keys(GRID, SUITE, ROOT, results)
    assert {name: len(keys) for name, keys in absent.items() if keys} == {
        "e4-awq": 400,
        "m14-q4": 3,
    }
    results["m14-q4"].append(make_row("ops/not_a_task/1", suite="test"))
    with pytest.raises(IncompleteResultsError, match="not part of the matrix"):
        missing_keys(GRID, SUITE, ROOT, results)


def test_two_answers_for_one_task_are_a_conflict():
    row = rows("e4-q4")[0]
    assert len(unique([row, row])) == 1
    with pytest.raises(IncompleteResultsError, match="two different results"):
        unique([row, row.model_copy(update={"success": not row.success})])


@pytest.mark.parametrize(
    ("candidate", "reference", "tasks", "kept"),
    [
        (76, 78, 100, True),
        (75, 78, 100, False),
        (234, 240, 300, True),
        (233, 240, 300, False),
        (80, 78, 100, True),
    ],
)
def test_the_tolerance_is_two_points_in_whole_tasks(candidate, reference, tasks, kept):
    assert within_tolerance(candidate, reference, tasks) is kept


def test_a_gap_names_every_changed_task():
    found = gap(rows("e4-q4", 24, "heldout"), rows("e4-bf16", 22, "heldout"), 100, seed=1)
    assert (found.candidate_passed, found.reference_passed, found.status) == (76, 78, "met")
    assert found.points == pytest.approx(-2.0) and found.low <= -2.0 <= found.high
    assert [row["task_id"] for row in found.changed] == TASKS["heldout"][22:24]
    assert gap(rows("a", 25, "heldout"), rows("b", 22, "heldout"), 100, seed=1).status == "missed"


def test_equal_counts_over_other_tasks_are_refused():
    left, right = rows("e4-q4", 5, "heldout"), rows("e4-bf16", 5, "heldout")
    left[-1] = left[-1].model_copy(update={"task_id": "ops/flag_value/9"})
    with pytest.raises(PairingError, match="no partner"):
        gap(left, right, 100, seed=1)
    with pytest.raises(PairingError, match="mixed suite"):
        gap(rows("a", 5, "heldout", "other"), right, 100, seed=1)
    with pytest.raises(IncompleteResultsError, match="99 of 100"):
        gap(rows("a", 5, "heldout")[1:], right[1:], 100, seed=1)


def test_a_full_matrix_gives_28_rows_and_12_verdicts(runs):
    lines, changed = table(GRID, SUITE, ROOT, everything(**{"m14-awq": 23, "e4-q4": 22}), runs)
    assert len(lines) == 28 and not any(line["reason"] for line in lines)
    verdicts = decisions(lines)
    assert len(verdicts) == 12
    # Three more failures are 1 point of the test tasks but 3 points of the held-out ones.
    assert {f"{v['artifact']}/{v['split']}" for v in verdicts if v["tolerance"] == "missed"} == {
        "m14-awq/heldout"
    }
    assert target_status(verdicts) == "missed"
    assert set(changed) == {f"{a}/{s}" for a in ("m14-awq", "e4-q4") for s in REPORTED}
    assert target_status(decisions(table(GRID, SUITE, ROOT, everything(), runs)[0])) == "met"


def test_missing_results_never_become_a_zero_loss(runs):
    results = everything()
    del results["e4-bf16"]
    results["g31-awq"] = [row for row in results["g31-awq"] if row.suite == "test"]
    lines, _ = table(GRID, SUITE, ROOT, results, runs)
    found = {(line["artifact"], line["split"]): line for line in lines}
    lost = found["g31-awq", "heldout"]
    assert (lost["tolerance"], lost["difference_points"]) == ("incomplete", None)
    assert lost["reason"] == "100 of 100 tasks not scored"
    assert found["g31-awq", "test"]["tolerance"] == "met"
    orphan = found["e4-q4", "test"]
    assert orphan["tolerance"] == "incomplete" and "e4-bf16 is incomplete" in orphan["reason"]
    assert orphan["passed"] == 280 and orphan["low"] is None
    assert target_status(decisions(lines)) == "incomplete"


def test_nothing_staged_means_28_rows_with_a_reason():
    lines, _ = table(GRID, SUITE, ROOT, {}, {})
    assert {line["reason"] for line in lines} == {"not staged"}
    assert target_status(decisions(lines)) == "incomplete"


def test_scores_of_a_replaced_build_are_kept_apart(runs, tmp_path):
    old = runs["e4-q4"]
    new = old.model_copy(update={"revision": "f" * 40})
    assert store_path(tmp_path, old, SUITE) != store_path(tmp_path, new, SUITE)


def test_the_matrix_loads_only_what_can_be_scored(runs, tmp_path):
    assert load_matrix(ROOT / "configs/eval/exports.yaml", ROOT) == []
    found = load_matrix(ROOT / "configs/eval/exports.yaml", tmp_path)
    assert [run.run_id for run in found] == [row.run_id for row in GRID.runs]
    assert {run.stage for run in found} == {"export"}


def test_a_reference_of_another_model_is_refused():
    document = GRID.model_dump(mode="json")
    document["runs"][1]["reference"] = "e4-bf16"
    with pytest.raises(ValueError, match="reference build of its own model"):
        Grid.model_validate(document)


def test_the_grid_matches_the_export_configs():
    from settings import load_all

    built = {
        name: (config.model, precision, config.artifact(config.reference), config.base.revision)
        for config in load_all(ROOT / "configs/export")
        for name, precision in config.artifacts.items()
    }
    assert built == {
        r.run_id: (r.base_model, r.precision, r.reference, r.tokenizer_revision) for r in GRID.runs
    }


def test_an_unavailable_build_keeps_its_reason_and_blocks_no_other(tmp_path):
    path = tmp_path / GRID.staged
    path.parent.mkdir(parents=True)
    gone = {"status": "unavailable", "reason": "vLLM cannot load it"}
    path.write_text(json.dumps({**PINS, "e4-awq": gone}))
    runs = staged_runs(GRID, tmp_path)
    assert runs.keys() == PINS.keys() - {"e4-awq"}
    results = {name: found for name, found in everything().items() if name != "e4-awq"}
    # The task lists are read from the root as well.
    tasks = tmp_path / "configs/eval/tasks"
    tasks.mkdir(parents=True, exist_ok=True)
    for name in REPORTED:
        shutil.copy(ROOT / f"configs/eval/tasks/{name}.jsonl", tasks)
    lines, _ = table(GRID, SUITE, tmp_path, results, runs)
    reasons = {line["artifact"]: line["reason"] for line in lines if line["reason"]}
    assert reasons == {"e4-awq": "unavailable: vLLM cannot load it"}
    assert target_status(decisions(lines)) == "incomplete"
