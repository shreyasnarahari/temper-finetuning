import asyncio
import json
import subprocess
import sys

import pytest

pytest.importorskip("langgraph", reason="needs the engine group")

from enginekit import (
    SIX,
    TASK_A,
    TASK_B,
    campaign,
    evaluation,
    opened,
    play,
    script,
    six_attempts,
)
from temper_engine.campaign import DecisionError, approve_all, record_decision
from temper_engine.nodes.verify import LostAttemptError
from temper_engine.scripted import ScriptedSampler
from temper_engine.store import LedgerError
from temper_sandbox.core.episode import trajectory_id
from temper_sandbox.core.errors import InternalToolError
from temper_sandbox.core.rng import make_rng
from temper_sandbox.domains import load_domain

MODEL = "temper/scripted@v1#none"


def names(run):
    """The short name and disposition of every attempt."""
    judged = run.engine.ledger.dispositions()
    return {(key.task_id, key.sample_index): value[0] for key, value in judged.items()}


# The six-attempt batch


def test_six_attempts_land_in_the_right_places(tmp_path):
    config, sampler = six_attempts()

    def look(run):
        ledger = run.engine.ledger
        kept = [row.traj_id for _, row in ledger.accepted()]
        return names(run), kept, ledger.usage(), ledger.yields(MODEL), ledger.dispositions()

    outcome, (found, kept, usage, yields, full) = play(config, tmp_path, look, sampler=sampler)
    assert outcome.status == "tasks_exhausted"
    assert found == {
        (TASK_A, 0): "accepted",
        (TASK_A, 1): "duplicate",
        (TASK_A, 2): "verifier_failed",
        (TASK_B, 0): "accepted",
        (TASK_B, 1): "verifier_failed",
        (TASK_B, 2): "infrastructure_failure",
    }
    assert kept == [trajectory_id(task, MODEL, 0, "test") for task in (TASK_A, TASK_B)]
    assert (usage["logical_attempts"], usage["stored_attempts"]) == (6, 5)
    assert yields == {"ops/missing_service": (1, 2), "ops/rollback_one": (2, 3)}
    reasons = {(key.task_id, key.sample_index): value[1] for key, value in full.items()}
    assert reasons[TASK_A, 1] == [f"exact_text:{kept[0]}:1.0"]
    assert "no_forbidden_writes" in reasons[TASK_A, 2]
    assert "no_tool_calls" in reasons[TASK_B, 1]
    assert reasons[TASK_B, 2] == ["transport"]


class Shuffled(ScriptedSampler):
    """Finishes the attempts in another order."""

    order = 0

    def policy(self, task, sample_index, temperature, seed, observe):
        policy = super().policy(task, sample_index, temperature, seed, observe)
        delay = make_rng(self.order, "delay", task.task_id, str(sample_index)).random() / 50
        act = policy.act

        async def slowly(messages, tools):
            await asyncio.sleep(delay)
            return await act(messages, tools)

        policy.act = slowly
        return policy


def test_completion_order_changes_nothing(tmp_path):
    config, sampler = six_attempts()
    _, expected = play(config, tmp_path / "plain", sampler=sampler)
    for order in range(4):
        shuffled = Shuffled(scripts=sampler.scripts)
        shuffled.order = order
        assert play(config, tmp_path / str(order), sampler=shuffled)[1] == expected


def test_a_fresh_process_reaches_the_same_result(tmp_path):
    program = (
        "import json, sys; from pathlib import Path; from enginekit import *\n"
        "config, sampler = six_attempts()\n"
        "print(json.dumps(play(config, Path(sys.argv[1]), sampler=sampler)[1]))"
    )
    found = []
    for seed in ("1", "2"):
        environment = {"PYTHONPATH": "tests", "PYTHONHASHSEED": seed, "PATH": "/usr/bin"}
        result = subprocess.run(
            [sys.executable, "-c", program, str(tmp_path / seed)],
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
        found.append(json.loads(result.stdout))
    config, sampler = six_attempts()
    assert found[0] == found[1] == play(config, tmp_path / "here", sampler=sampler)[1]


# Trouble


def test_a_programming_error_stops_the_batch_and_is_not_forgotten(tmp_path, monkeypatch):
    """Every sibling is asked again only if it left no answer, and none is skipped."""
    config, sampler = six_attempts()
    _, expected = play(config, tmp_path / "control", sampler=sampler)
    registry = load_domain("ops").registry
    tool = registry.get("ops.rollback_deploy")

    def broken(world, args):
        raise KeyError("a bug in our code")

    monkeypatch.setitem(registry._tools, tool.spec.name, type(tool)(tool.spec, tool.args, broken))
    for _ in range(2):  # a second try must fail again instead of dropping the attempt
        with pytest.raises(InternalToolError, match="rollback_deploy"):
            play(config, tmp_path / "broken", sampler=sampler)
    monkeypatch.setitem(registry._tools, tool.spec.name, tool)
    assert play(config, tmp_path / "broken", sampler=sampler)[1] == expected


def test_an_attempt_without_any_outcome_is_an_error(tmp_path, monkeypatch):
    config, sampler = six_attempts()
    ledger = "temper_engine.store.Ledger.record_failure"
    monkeypatch.setattr(ledger, lambda *arguments: None)
    with pytest.raises(LostAttemptError, match=r"missing_service/7#2"):
        play(config, tmp_path, sampler=sampler)


class Stuck(ScriptedSampler):
    def policy(self, task, sample_index, temperature, seed, observe):
        policy = super().policy(task, sample_index, temperature, seed, observe)
        if (task.task_id, sample_index) == (TASK_A, 1):

            async def never(messages, tools):
                await asyncio.sleep(60)

            policy.act = never
        return policy


def test_a_slow_rollout_times_out_and_its_siblings_finish(tmp_path):
    config, sampler = six_attempts()
    config = config.model_copy(update={"rollout_deadline_seconds": 0.5})
    key = (TASK_A, 1)

    def look(run):
        return names(run), run.engine.ledger.failures(run.engine.key(*key))

    _, (found, failures) = play(config, tmp_path, look, sampler=Stuck(scripts=sampler.scripts))
    assert found[key] == "infrastructure_failure"
    assert found[TASK_A, 0] == found[TASK_B, 0] == "accepted"
    assert failures == [("timeout", "no answer within 0.5 s, retries included")]


def test_infrastructure_failures_can_be_asked_again(tmp_path):
    config, sampler = six_attempts()
    config = config.model_copy(update={"infrastructure_retries": 1})
    _, still_down = play(config, tmp_path / "down", names, sampler=sampler)
    assert still_down[TASK_B, 2] == "infrastructure_failure"

    class Recovers(ScriptedSampler):
        asked = 0

        def policy(self, task, sample_index, *rest):
            if (task.task_id, sample_index) == (TASK_B, 2):
                self.asked += 1
                name = None if self.asked == 1 else "golden"
                self.scripts[TASK_B, 2] = script(TASK_B, name)
            return super().policy(task, sample_index, *rest)

    recovering = Recovers(scripts=dict(sampler.scripts))

    def look(run):
        return names(run), run.engine.ledger.usage()

    _, (found, usage) = play(config, tmp_path / "up", look, sampler=recovering)
    assert found[TASK_B, 2] == "duplicate"  # it repeats sample 0 word for word
    assert (usage["logical_attempts"], usage["repeated_launches"]) == (6, 1)


def test_evaluation_text_never_gets_a_slot(tmp_path):
    config, sampler = six_attempts()
    instruction = load_domain("ops").compiled("rollback_one", 101).instruction
    _, found = play(config, tmp_path, names, sampler=sampler, evaluation=evaluation(instruction))
    assert [found[TASK_A, index] for index in range(3)] == [
        "contaminated",
        "contaminated",
        "verifier_failed",
    ]


# Audits


def audited(tmp_path, **changes):
    config, sampler = six_attempts()
    config = config.model_copy(update={"audit_every": 1, "reviewer": "human", **changes})
    return config, {"sampler": sampler}


def answer(audit, *, decision="accept", defects=(), reviewer="r"):
    form = approve_all(audit)
    form["reviewer"] = reviewer
    for row in form["rows"]:
        row |= {"decision": decision, "defects": list(defects)}
        if decision != "accept":
            row["checks"] = {**row["checks"], "end_state": "fail"}
    return form


def test_every_block_waits_for_one_decision(tmp_path):
    config, options = audited(tmp_path)

    async def go():
        async with opened(config, tmp_path, **options) as run:
            ledger = run.engine.ledger
            for number in (1, 2):
                outcome = await run.run()
                assert outcome.status == "audit_pending"
                assert outcome.detail["audit_id"] == f"block-{number:04d}"
                assert ledger.accepted() == []  # nothing counts before the decision
                again = await run.run()
                assert again.detail == outcome.detail
                audit = ledger.audit(outcome.detail["audit_id"])
                assert record_decision(ledger, answer(audit)) is True
                assert record_decision(ledger, answer(audit)) is False
                with pytest.raises(LedgerError, match="different decision"):
                    record_decision(ledger, answer(audit, reviewer="other"))
            assert (await run.run()).status == "tasks_exhausted"
            assert len(ledger.accepted()) == 2
            assert ledger.finished_audits() == 2
            assert record_decision(ledger, answer(audit)) is False
            assert (await run.run()).status == "tasks_exhausted"
            assert ledger.finished_audits() == 2
            with pytest.raises(LedgerError, match="no audit block-0009"):
                record_decision(ledger, {"audit_id": "block-0009"})
            with pytest.raises(DecisionError, match="has no decision"):
                record_decision(ledger, {**answer(audit), "rows": []})

    asyncio.run(go())


def test_an_unusable_answer_is_asked_for_again(tmp_path):
    """The node itself checks the answer, so a bad one cannot slip past the command line."""
    from langgraph.types import Command
    from temper_engine.campaign import graph_storage
    from temper_engine.graph import build_graph
    from temper_engine.store import GRAPH_FILE

    config, options = audited(tmp_path)

    async def go():
        async with opened(config, tmp_path, **options) as run:
            audit = run.engine.ledger.audit((await run.run()).detail["audit_id"])
            async with graph_storage(tmp_path / GRAPH_FILE) as saver:
                graph = build_graph(run.engine, saver)

                async def errors(value):
                    result = await graph.ainvoke(Command(resume=value), run.thread)
                    (question,) = result["__interrupt__"]
                    assert question.value["audit_id"] == audit.audit_id
                    return " ".join(question.value["errors"])

                assert "waiting for block-0001" in await errors(
                    {**answer(audit), "audit_id": "block-0007"}
                )
                assert "defects.0" in await errors(
                    answer(audit, decision="reject", defects=["bad vibes"])
                )
                assert "at least one defect" in await errors(answer(audit, decision="reject"))
                form = answer(audit)
                form["rows"][0]["traj_id"] = "unknown"
                assert "not in the sample" in await errors(form)
                assert "has no decision" in await errors({**answer(audit), "rows": []})
                form = answer(audit)
                form["rows"][0]["checks"].pop("end_state")
                assert "judge every aspect" in await errors(form)

    asyncio.run(go())


def test_a_rejected_row_loses_its_slot_and_is_replaced(tmp_path):
    config = campaign(reviewer="human", audit_every=10, audit_sample=2)

    async def go():
        async with opened(config, tmp_path, sampler=ScriptedSampler(0, 0)) as run:
            ledger, rejected = run.engine.ledger, []
            while (outcome := await run.run()).status == "audit_pending":
                audit = ledger.audit(outcome.detail["audit_id"])
                bad = not rejected
                form = answer(audit, decision="reject", defects=["wrong_end_state"])
                record_decision(ledger, form if bad else answer(audit))
                rejected += audit.sample if bad else ()
            assert outcome.status == "complete"
            kept = [row.traj_id for _, row in ledger.accepted()]
            assert len(kept) == 20 and not set(kept) & set(rejected)
            judged = ledger.dispositions()
            for traj_id in rejected:
                name, reasons, _ = judged[ledger.key_of(traj_id)]
                assert (name, reasons) == ("audit_rejected", ["block-0001", "wrong_end_state"])
            ledger.check()

    asyncio.run(go())


# A whole campaign


def test_a_campaign_fills_every_quota(tmp_path):
    def look(run):
        ledger = run.engine.ledger
        return ledger.fingerprint(), ledger.usage(), run.engine.population()

    outcome, (found, usage, population) = play(campaign(), tmp_path, look)
    assert outcome.status == "complete"
    assert found["accepted"] == 20
    assert population.deficits() == {}
    assert max(population.templates.values()) <= 2
    assert sum(found["dispositions"].values()) == usage["logical_attempts"]
    assert found["audits"] == 2


def test_a_requested_stop_ends_between_steps_and_loses_nothing(tmp_path):
    _, control = play(campaign(), tmp_path / "control")

    async def go():
        launched = 0

        def hook(name):
            nonlocal launched
            launched += name == "launched"
            if launched == 30:
                run.request_stop()

        async with opened(campaign(), tmp_path / "work", hook=hook) as run:
            return await run.run()

    assert asyncio.run(go()).status == "paused"
    assert play(campaign(), tmp_path / "work")[1] == control


def test_a_finished_campaign_stays_finished(tmp_path):
    first = play(campaign(), tmp_path)
    assert play(campaign(), tmp_path)[1] == first[1]


def test_the_configured_offline_campaign_uses_the_real_index(tmp_path):
    from enginekit import ROOT
    from temper_engine.campaign import evaluation_for
    from temper_engine.config import load_campaign

    config = load_campaign(ROOT / "configs/engine/fake.yaml")
    index = evaluation_for(config, ROOT)
    assert index.count == 5433 + 500
    outcome, found = play(config, tmp_path, evaluation=index)
    assert (outcome.status, found["accepted"]) == ("complete", 100)
    assert "contaminated" not in found["dispositions"]


def test_six_scripts_are_what_they_claim():
    assert sum(name == "golden" for name in SIX.values()) == 3
