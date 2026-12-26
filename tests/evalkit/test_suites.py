"""The committed suites, and proof that validation notices tampering."""

import asyncio
import json
import shutil

import pytest
from support import ROOT
from temper_eval import suites
from temper_eval.external import BENCHMARKS, ids, instructions
from temper_sandbox.core.records import Task
from temper_sandbox.core.storage import read_jsonl, write_jsonl

CONFIG = ROOT / "configs" / "eval"


@pytest.fixture(scope="module")
def suite():
    return suites.load(CONFIG / "suites.yaml")


@pytest.fixture
def copy(tmp_path):
    shutil.copytree(CONFIG, tmp_path / "configs" / "eval")
    return tmp_path


def problems(root):
    return suites.validate(root, root / "configs" / "eval" / "suites.yaml")


def test_the_committed_suites_are_valid(suite):
    assert suites.validate(ROOT, CONFIG / "suites.yaml") == []
    assert {name: entry.count for name, entry in suite.suites.items()} == suites.EXPECTED
    assert set(suite.suites["test"].per_domain.values()) == {60}
    assert suite.suites["heldout"].per_domain == {"pr_review": 100}


def test_every_template_is_represented_equally(suite):
    for name, per_template in suites.PER_TEMPLATE.items():
        counts = {}
        for task in suite.tasks(ROOT, name):
            key = (task.domain, task.template)
            counts[key] = counts.get(key, 0) + 1
        assert set(counts.values()) == {per_template}
        assert len(counts) == (20 if name == "heldout" else 100)


def edit_tasks(root, name, change):
    path = root / "configs" / "eval" / "tasks" / f"{name}.jsonl"
    write_jsonl(path, change(read_jsonl(path, Task)))


@pytest.mark.parametrize(
    ("name", "change", "reason"),
    [
        ("dev", lambda tasks: tasks[1:], "missing or changed"),
        (
            "test",
            lambda tasks: [tasks[0].model_copy(update={"optimal_steps": 9}), *tasks[1:]],
            "missing or changed",
        ),
    ],
)
def test_edited_task_files_are_noticed(copy, name, change, reason):
    edit_tasks(copy, name, change)
    assert any(reason in problem for problem in problems(copy))


def repinned(root, name):
    """Update the digests as someone hiding an edit would."""
    path = root / "configs" / "eval" / "suites.yaml"
    suite = suites.load(path)
    tasks = suite.tasks(root, name)
    entry = suites._describe(root, root / suite.suites[name].path, tasks)
    return suite.model_copy(update={"suites": {**suite.suites, name: entry}})


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"optimal_steps": 9}, "builds a different task"),
        ({"instruction": "Something easier."}, "builds a different task"),
        ({"split": "train"}, "belongs to"),
    ],
)
def test_a_repinned_edit_is_still_noticed(copy, change, reason):
    edit_tasks(copy, "dev", lambda tasks: [tasks[0].model_copy(update=change), *tasks[1:]])
    found = asyncio.run(suites.problems(copy, repinned(copy, "dev")))
    assert any(reason in problem for problem in found)
    assert "the suite ID does not match its contents" in found


def test_a_review_task_hidden_in_dev_is_noticed(copy):
    stolen = read_jsonl(copy / "configs/eval/tasks/heldout.jsonl", Task)[0]
    edit_tasks(copy, "dev", lambda tasks: [stolen, *tasks[1:]])
    found = asyncio.run(suites.problems(copy, repinned(copy, "dev")))
    assert any("is labelled heldout inside dev" in problem for problem in found)
    assert any("repeats an earlier task" in problem for problem in found)


def test_changed_scoring_code_invalidates_the_suite(suite, monkeypatch):
    monkeypatch.setattr(suites, "sandbox_hash", lambda: "different")
    found = asyncio.run(suites.problems(ROOT, suite))
    assert found[0].startswith("the sandbox code changed")
    assert suites.suite_id({n: e.sha256 for n, e in suite.suites.items()}) != suite.suite_id


def test_a_frozen_suite_cannot_be_rebuilt(copy):
    path = copy / "configs" / "eval" / "suites.yaml"
    path.write_text(path.read_text("utf-8").replace("status: provisional", "status: frozen"))
    directory = copy / "configs" / "eval"
    with pytest.raises(RuntimeError, match="is frozen"):
        suites.build(
            copy, directory, directory / "external.json", directory / "instruction_index.jsonl"
        )


def test_external_pins_match_the_index():
    manifest = json.loads((CONFIG / "external.json").read_text("utf-8"))
    assert set(manifest) == {benchmark.name for benchmark in BENCHMARKS}
    for benchmark in BENCHMARKS:
        assert len(ids(CONFIG / "instruction_index.jsonl", benchmark.name)) == benchmark.count
        assert manifest[benchmark.name]["revision"] == benchmark.revision
    assert sum(benchmark.count for benchmark in BENCHMARKS) == 5433


def test_only_user_turns_of_bfcl_are_indexed():
    turns = [
        [{"role": "system", "content": "s"}, {"role": "user", "content": "one"}],
        [{"role": "user", "content": "two"}],
    ]
    line = json.dumps({"id": "x", "question": turns})
    assert list(instructions("bfcl_multi_turn_base", [line, ""])) == [("x", "one\ntwo")]
