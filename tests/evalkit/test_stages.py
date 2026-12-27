"""The eight stage rows: measured values from stored attempts, or the reason why there are none."""

import csv
import json
import shutil

import pytest
import yaml
from evalrows import make_row
from support import ROOT
from temper_eval import stages
from temper_eval.results import ResultStore
from temper_eval.runner import REPORTED, load_matrix, required, store_path
from temper_eval.suites import load

SUITE = load(ROOT / "configs/eval/suites.yaml")
ROWS = stages.load_stages(ROOT / "configs/eval/stages.yaml")
BASE = next(row for row in ROWS if row.run_id == "base-gemma4-e4b-bf16")


class Envelope:
    def model_dump_json(self):
        return "{}"


def fill(stores, run, failed=()):
    """Every required attempt of a complete run. Tasks in `failed` fail every time."""
    store = ResultStore(store_path(stores, run, SUITE), run.identity(SUITE))
    seeds = SUITE.protocol["sample_seeds"]
    with store._connect() as db:
        for (task, mode, slot), (suite, found) in required(SUITE, ROOT, REPORTED).items():
            row = make_row(
                task,
                suite=suite,
                suite_id=SUITE.suite_id,
                sandbox_hash=SUITE.sandbox_hash,
                model_id=run.model_id,
                mode=mode,
                slot=slot,
                seed=0 if mode == "greedy" else seeds[slot],
                call_policy=found.call_policy,
                success=task not in failed,
            )
            db.execute(
                "INSERT INTO attempts VALUES (?,?,?,?,?)", (*row.key, row.model_dump_json(), "{}")
            )


def line(row, stores, external, root=ROOT):
    return stages.stage_line(row, SUITE, root, stores, external)


def test_the_table_has_the_eight_rows_of_the_plan():
    assert [(row.model, row.stage) for row in ROWS] == [
        *(("gemma-4-31b", stage) for stage in ("base", "sft")),
        *(("ministral-3-14b", stage) for stage in ("base", "sft", "dpo")),
        *(("gemma-4-e4b", stage) for stage in ("base", "sft", "grpo")),
    ]


def test_a_measured_row_repeats_the_stored_attempts(tmp_path):
    (run,) = [r for r in load_matrix(ROOT / BASE.matrix) if r.run_id == BASE.run_id]
    failed = {task.task_id for task in SUITE.tasks(ROOT, "heldout")[:25]}
    fill(tmp_path, run, failed)
    (tmp_path / f"{BASE.run_id}.json").write_text(
        json.dumps({"ifeval": {"value": 0.83, "n": 541}, "bfcl": {"value": 0.7, "n": 1240}})
    )
    found = line(BASE, tmp_path, tmp_path)
    assert found["test_success_at_1"] == 1.0
    assert (found["heldout_success_at_1"], found["heldout_pass_at_3"]) == (0.75, 0.75)
    assert (found["ifeval_strict"], found["bfcl_v4_subset"]) == (0.83, 0.7)
    assert (found["missing"], found["acceptance"]) == (None, "not applicable")


def test_an_incomplete_run_gives_no_number(tmp_path):
    (run,) = [r for r in load_matrix(ROOT / BASE.matrix) if r.run_id == BASE.run_id]
    fill(tmp_path, run)
    with ResultStore(store_path(tmp_path, run, SUITE), run.identity(SUITE))._connect() as db:
        db.execute("DELETE FROM attempts WHERE rowid = 1")
    found = line(BASE, tmp_path, tmp_path)
    assert found["test_success_at_1"] is None and found["heldout_success_at_1"] is None
    assert "1 attempts missing" in found["missing"]
    assert "ifeval has not been run" in found["missing"]


def test_acceptance_is_copied_from_the_decision(tmp_path):
    grpo = next(row for row in ROWS if row.stage == "grpo")
    sft = next(row for row in ROWS if row.run_id == "g31-fp8")
    assert stages.acceptance(grpo, tmp_path) == "unmeasured"
    for path, content in (
        (grpo.decision, {"status": "missed"}),
        (sft.decision, {"g31-fp8": {"overall": "met"}, "other": {"overall": "missed"}}),
    ):
        (tmp_path / path).parent.mkdir(parents=True)
        (tmp_path / path).write_text(json.dumps(content))
    assert stages.acceptance(grpo, tmp_path) == "missed"
    assert stages.acceptance(sft, tmp_path) == "met"


def test_tables_keep_full_precision_and_show_gaps(tmp_path):
    third = {**line(BASE, tmp_path, tmp_path), "test_success_at_1": 1 / 3}
    stages.write_csv(tmp_path / "stages.csv", [third])
    with open(tmp_path / "stages.csv", newline="") as handle:
        (saved,) = csv.DictReader(handle)
    assert float(saved["test_success_at_1"]) == 1 / 3 and saved["heldout_pass_at_3"] == ""
    text = stages.stage_markdown([third])
    assert "| 33.3 | – |" in text and "have not been scored" in text


@pytest.fixture
def pinned(tmp_path):
    """The repository's configs, with M4's checkpoints selected."""
    shutil.copytree(ROOT / "configs/export", tmp_path / "configs/export")
    path = tmp_path / "configs/export/gemma4_e4b.yaml"
    document = yaml.safe_load(path.read_text())
    document["adapters"][0] |= {"step": 1000, "revision": "a" * 40, "adapter_sha256": "b" * 64}
    path.write_text(yaml.safe_dump(document))
    return tmp_path


def test_a_selected_checkpoint_can_be_scored(pinned):
    matrix = ROOT / "configs/eval/trained.yaml"
    assert load_matrix(matrix, ROOT) == [], "nothing is selected yet"
    (run,) = load_matrix(matrix, pinned)
    assert (run.run_id, run.stage, run.model) == ("sft-gemma4-e4b", "sft", "google/gemma-4-E4B-it")
    assert run.adapter == "sft-gemma4-e4b-r16@" + "a" * 40
    assert (ROOT / run.serve_job).exists()


@pytest.mark.parametrize("stage", ["dpo", "grpo"])
def test_decide_compares_export_to_its_trained_sft_parent(pinned, monkeypatch, stage):
    from temper_eval import cli
    from typer.testing import CliRunner

    monkeypatch.chdir(pinned)
    shutil.copytree(ROOT / "configs/eval", pinned / "configs/eval")
    candidate = next(row for row in ROWS if row.stage == stage)
    parent = next(row for row in ROWS if row.model == candidate.model and row.stage == "sft")
    trained = yaml.safe_load(parent.matrix.read_text())["runs"]
    path = pinned / next(r["export"] for r in trained if r["run_id"] == parent.run_id)
    config = yaml.safe_load(path.read_text())
    sft, last = config["adapters"]
    sft.update(step=70, revision="a" * 40, adapter_sha256="b" * 64)
    last.update(step=90, revision="c" * 40, adapter_sha256="d" * 64)
    path.write_text(yaml.safe_dump(config))
    base = config["base"]
    pin = {
        "repository": "org/private",
        "revision": "e" * 40,
        "sha256": "0" * 64,
        "lineage": {"base": base, "adapters": [sft, last]},
        "parent_sha256": {
            f"{base['repository']}@{base['revision']}": "1" * 64,
            f"{stage}/{last['run']}": last["adapter_sha256"],
        },
    }
    staged = pinned / "configs/export/staged.json"
    staged.write_text(json.dumps({candidate.run_id: pin}))
    for row in (parent, candidate):
        run = next(r for r in load_matrix(row.matrix) if r.run_id == row.run_id)
        fill(pinned, run)
    dev = {
        "run_id": last["run"],
        "step": last["step"],
        "checkpoint_revision": last["revision"],
        "suite_id": SUITE.suite_id,
        "tasks": 100,
        "passed": 77,
        "no_call_tasks": 25,
        "no_call_passed": 20,
    }
    command = [
        "decide",
        "--stage",
        stage,
        "--candidate",
        candidate.run_id,
        "--parent",
        parent.run_id,
        "--store",
        str(pinned),
        "--dev",
        "dev.json",
        "--stopped",
        "finished",
        "--gpu-hours",
        "0",
        "--usd",
        "0",
        "--output",
        "decision.json",
    ]
    if stage == "grpo":
        command += ["--matrix", str(candidate.matrix), "--parent-matrix", str(parent.matrix)]
    # Suite replay is tested independently. Use the same real task files and result stores here.
    monkeypatch.setattr(cli, "_suite", lambda path: SUITE)
    for revision in (base["revision"], pin["revision"]):
        (pinned / "dev.json").write_text(json.dumps([{**dev, "checkpoint_revision": revision}]))
        result = CliRunner().invoke(cli.app, command)
        assert result.exit_code == 1 and "selected checkpoint" in result.output
    (pinned / "dev.json").write_text(json.dumps([dev]))
    result = CliRunner().invoke(cli.app, command)
    assert result.exit_code == 0, (result.output, result.exception)
    decision = json.loads((pinned / "decision.json").read_text())
    assert decision["selected_step"] == last["step"]
    assert decision["candidate_run"] == candidate.run_id
    sft["revision"] = "f" * 40
    path.write_text(yaml.safe_dump(config))
    result = CliRunner().invoke(cli.app, command)
    assert result.exit_code == 1 and "lineage" in result.output
