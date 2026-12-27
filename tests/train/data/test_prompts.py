"""05D: where a verified trajectory may be cut, and what the model sees there."""

import pytest
from policykit import NOTHING, triage
from stepkit import written
from temper_engine.overlap import EvaluationIndex
from temper_sandbox.core.splits import SplitError
from temper_sandbox.domains import load_domain
from temper_train.config import RewardSpec
from temper_train.data import prompts
from temper_train.data.masking import build
from temper_train.data.rows import MixError, conversation
from temper_train.rewards import score_turn
from trainkit import _episode, episodes, real_family, toy_families

LIMIT = 100_000


@pytest.fixture(scope="module")
def family(tmp_path_factory):
    return toy_families(tmp_path_factory.mktemp("families"))["gemma-4-e4b"]


def cut(records, family, evaluation=NOTHING, limit=LIMIT):
    return prompts.cut_all(records, evaluation, family, limit)


def test_every_decision_of_an_episode_gets_its_kind(family):
    record = _episode("triage", "stale_ticket", 11)
    record.trajectory.source = "policy"
    found = cut([record], family)
    assert [row.kind for row in found.rows] == ["call", "recovery", "final"]
    assert {(row.source, row.license) for row in found.rows} == {
        (record.trajectory.source, record.trajectory.license)
    }
    assert [row.decision_index for row in found.rows] == [0, 1, 2]
    assert [row.kind for row in cut([_episode("triage", "draft_reply", 1)], family).rows] == [
        "direct"
    ]
    assert [row.kind for row in cut([_episode("ops", "missing_region", 1)], family).rows] == [
        "clarify"
    ]


def test_the_prompt_is_the_start_of_the_training_text(family):
    """A first turn, a turn after two parallel results and an answer after an earlier error."""
    for name, depth, prior in (
        ("triage/assign_urgent", 0, None),
        ("triage/reconcile_duplicates", 2, "parallel"),
        ("triage/unavailable_agent", 3, "error"),
    ):
        domain, template = name.split("/")
        record = _episode(domain, template, 11)
        row = cut([record], family).rows[depth]
        if prior == "parallel":
            assert [m.role for m in row.prefix[-2:]] == ["tool", "tool"]
        if prior == "error":
            assert any('"error"' in (m.content or "") for m in row.prefix) and row.kind == "final"
        example = build(family, *conversation(record))
        ids = prompts.prompt_ids(family, row)
        assert ids == example.input_ids[: example.spans[depth][0]] and row.tokens == len(ids)


def test_the_answer_stays_out_of_the_prompt(family):
    domain, _, compiled = triage("assign_urgent")
    row = cut([_episode("triage", "assign_urgent", 11)], family).rows[1]
    text = family.tokenizer.decode(prompts.prompt_ids(family, row), skip_special_tokens=False)
    assert row.reference["teacher_calls"] == ["triage.assign"]
    assert compiled.golden[-1] not in text and "optimal" not in text and "teacher" not in text
    assert domain.system_prompt[:30] in text


def test_golden_turns_of_all_kinds_score_a_full_success(family):
    kinds = dict.fromkeys(("direct", "clarify", "recover", "parallel", "multi", "distract"), 5)
    records = episodes(kinds)
    found = cut(records, family)
    golden = {r.trajectory.traj_id: r for r in records}
    for row in found.rows:
        task = row.task
        turns = load_domain(task.domain).compiled(task.template, task.seed).golden
        text = written(task.domain, turns[row.decision_index])
        score = score_turn(row, text, family="gemma4", spec=RewardSpec())
        assert score.success and score.total in (1.0, 1.4), (row.kind, task.task_id, score)
        assert row.traj_id in golden
    assert found.dropped == {}
    assert {row.kind for row in found.rows} == {"direct", "clarify", "call", "recovery", "final"}


def test_equal_prefixes_are_kept_once(family):
    record = _episode("triage", "assign_urgent", 11)
    twin = record.model_copy(deep=True)
    twin.trajectory.traj_id = "f" * 64
    found = cut([record, twin], family)
    assert len(found.rows) == 3 and found.dropped["same_prefix"] == 3


def test_long_prompts_are_dropped_whole_and_counted(family):
    record = _episode("triage", "assign_urgent", 11)
    longest = max(row.tokens for row in cut([record], family).rows)
    found = cut([record], family, limit=longest - 1)
    assert len(found.rows) == 2 and found.dropped == {"too_long": 1}
    assert found.too_long == {"triage, turn 3": 1}


def test_unsupported_and_foreign_trajectories_stay_out(family, monkeypatch):
    record = _episode("triage", "assign_urgent", 11)
    seen = EvaluationIndex([("suite", "1", record.task.instruction)])
    assert cut([record], family, seen).dropped == {"overlaps_evaluation": 3}
    failed = _episode("triage", "assign_urgent", 11, wrong=True)
    with pytest.raises(MixError, match="not a verified success"):
        cut([failed], family)
    domain = load_domain("pr_review")
    held = record.model_copy(
        update={"task": domain.task(sorted(domain.templates)[0], 1_200_001, "heldout")}
    )
    with pytest.raises(SplitError):
        cut([held], family)
    monkeypatch.setitem(prompts.oracle_for.__globals__["SUPPORTED"], "triage", ())
    found = cut([record], family)
    assert found.rows == [] and found.dropped == {"no_reliable_predicate": 3}
    assert found.support["triage/assign_urgent"] == {"skipped": 3}


def test_a_version_is_balanced_and_complete(family, tmp_path):
    kinds = dict.fromkeys(("direct", "clarify", "recover", "multi", "single"), 20)
    found = cut(episodes(kinds), family)
    chosen = prompts.choose(found.rows, 60, 4, 3407)
    assert len(chosen) == 60 and chosen == prompts.choose(found.rows[::-1], 60, 4, 3407)
    counts = prompts.summarize(found, chosen)
    assert max(counts["domains"].values()) <= 16
    assert min(counts["kinds"].values()) >= 5
    templates = [f"{r.task.domain}/{r.task.template}" for r in chosen]
    assert max(map(templates.count, templates)) <= 4
    document = prompts.write(
        found, chosen, tmp_path / "v", version="g", parents={"dataset": "v0.1"}, seed=3407
    )
    rows, digest = prompts.read_prompts(tmp_path / "v")
    assert rows == chosen and digest == document["summary"]["ids_sha256"]
    assert not document["files"][0]["public"]
    with pytest.raises(MixError, match="written once"):
        prompts.write(found, chosen, tmp_path / "v", version="g", parents={}, seed=1)


def test_real_prompts_fit_into_2048_tokens():
    real = real_family("gemma-4-e4b")
    if real is None:
        pytest.skip("the real tokenizer is not on this machine")
    found = cut(episodes({"multi": 25, "parallel": 15, "recover": 10}), real, limit=2048)
    lost = found.dropped["too_long"] / (len(found.rows) + found.dropped["too_long"])
    assert lost < 0.1, dict(found.too_long)
