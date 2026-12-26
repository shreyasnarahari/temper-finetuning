"""Adapters for the public benchmarks, on files shaped like the ones the pinned scorers write."""

import json

import pytest
from support import ROOT
from temper_eval import bfcl, ifeval
from temper_eval.external import BFCL_CATEGORIES, ids
from temper_eval.metrics import IncompleteResultsError

INDEX = ROOT / "configs/eval/instruction_index.jsonl"


def write_ifeval(directory, keys, passed, reported=None):
    folder = directory / "model"
    folder.mkdir()
    samples = [{"doc": {"key": int(key)}, "prompt_level_strict_acc": key in passed} for key in keys]
    value = len(passed) / len(keys) if reported is None else reported
    results = {"results": {"ifeval": {"prompt_level_strict_acc,none": value}}}
    results["lm_eval_version"] = "0.4.13"
    (folder / "results_2026.json").write_text(json.dumps(results), "utf-8")
    lines = "\n".join(json.dumps(sample) for sample in samples)
    (folder / "samples_ifeval_2026.jsonl").write_text(lines + "\n", "utf-8")


def test_a_complete_ifeval_run_is_accepted(tmp_path):
    keys = sorted(ids(INDEX, "ifeval"))
    write_ifeval(tmp_path, keys, set(keys[:100]))
    result = ifeval.read(tmp_path, INDEX)
    assert (result["n"], result["value"]) == (541, 100 / 541)


@pytest.mark.parametrize("damage", ["missing", "repeated", "foreign"])
def test_an_ifeval_run_on_other_prompts_is_refused(tmp_path, damage):
    keys = sorted(ids(INDEX, "ifeval"))
    changed = {"missing": keys[1:], "repeated": [*keys, keys[0]], "foreign": [*keys[1:], "7"]}
    write_ifeval(tmp_path, changed[damage], set())
    with pytest.raises(IncompleteResultsError, match="pinned prompts"):
        ifeval.read(tmp_path, INDEX)


def test_an_ifeval_score_must_match_its_samples(tmp_path):
    write_ifeval(tmp_path, sorted(ids(INDEX, "ifeval")), set(), reported=0.9)
    with pytest.raises(IncompleteResultsError, match=r"reports 0\.9"):
        ifeval.read(tmp_path, INDEX)


def test_the_ifeval_key_travels_in_the_environment():
    command = ifeval.command("m", "http://h/v1/", ROOT)
    assert "base_url=http://h/v1/chat/completions" in command[5]
    assert "secret" not in " ".join(command)
    assert ifeval.environment("secret")["OPENAI_API_KEY"] == "secret"


def write_bfcl(directory, **totals):
    for category, count in {**BFCL_CATEGORIES, **totals}.items():
        path = directory / "score" / f"BFCL_v4_{category}_score.json"
        path.parent.mkdir(exist_ok=True)
        summary = {"accuracy": 0.5, "correct_count": count // 2, "total_count": count}
        path.write_text(json.dumps(summary) + '\n{"id": "a failure"}\n', "utf-8")


def test_complete_bfcl_scores_are_accepted(tmp_path):
    write_bfcl(tmp_path)
    result = bfcl.read(tmp_path)
    assert (result["n"], result["value"]) == (1240, 0.5)
    assert set(result["categories"]) == set(BFCL_CATEGORIES)


def test_partial_bfcl_scores_are_refused(tmp_path):
    write_bfcl(tmp_path, parallel=199)
    with pytest.raises(IncompleteResultsError, match="parallel scored 199 of 200"):
        bfcl.read(tmp_path)
    (tmp_path / "score/BFCL_v4_multiple_score.json").unlink()
    with pytest.raises(IncompleteResultsError, match="multiple has 0 score files"):
        bfcl.read(tmp_path)
