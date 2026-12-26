"""ops/rollback_one/101: the reviewed episode that later milestones build on."""

import asyncio
import json

import pytest
from temper_sandbox.core.domain import call
from temper_sandbox.core.episode import replay, run_attempt, run_episode
from temper_sandbox.core.errors import MalformedReplyError, PolicyTransportError
from temper_sandbox.core.records import Message

SERVICE, OTHER = "svc-checkout", "svc-billing"
LIST = [call("list_services")]
READ = [call("get_deploy", service_id=SERVICE)]
ROLL = [call("rollback_deploy", service_id=SERVICE, version=17)]
DONE = "Rolled back svc-checkout. It now runs version 17."


@pytest.fixture
def ops(domain_factory):
    return domain_factory("ops")


@pytest.fixture
def task(ops):
    return ops.task("rollback_one", 101, "train")


def outputs(envelope):
    return [json.loads(m.content) for m in envelope.trajectory.messages if m.role == "tool"]


def test_the_world_holds_the_documented_facts(ops):
    services = ops.make_backend(101).snapshot()["state"]["services"]
    assert services[SERVICE]["current_version"] == 18
    assert services[SERVICE]["last_healthy_version"] == 17
    assert services[OTHER]["current_version"] == 43


def test_the_golden_episode_step_by_step(ops, task, play, assert_unchanged):
    before = ops.make_backend(101).snapshot()
    envelope = play(ops, task, [LIST, READ, ROLL, DONE])
    listed, deploy, rolled = outputs(envelope)
    identifiers = [row["service_id"] for row in listed]
    assert identifiers == sorted(identifiers) and {SERVICE, OTHER} <= set(identifiers)
    assert (deploy["current_version"], deploy["last_healthy_version"]) == (18, 17)
    assert rolled["current_version"] == 17
    verdict = envelope.trajectory.verdict
    assert (verdict.success, verdict.steps, verdict.invalid_calls) == (True, 4, 0)
    assert task.optimal_steps == 4

    backend = replay(envelope, ops).backend
    writes = [event for event in backend.events if event.changes]
    assert [event.tool for event in writes] == ["ops.rollback_deploy"]
    assert writes[0].arguments == {"service_id": SERVICE, "version": 17}
    assert writes[0].changes[f"services.{SERVICE}.current_version"] == [18, 17]
    assert_unchanged(before, backend.snapshot(), [f"services.{SERVICE}.*"])
    assert backend.world.state["services"][OTHER]["current_version"] == 43


# The deliberate mistakes


def test_claiming_without_acting(ops, task, play):
    checks = play(ops, task, [LIST, READ, DONE]).trajectory.verdict.checks
    assert checks["final_state"] is False
    assert checks["answer_mentions_version"] is True


def test_a_repaired_side_effect_is_still_a_side_effect(ops, play):
    """An unrelated flag is switched and switched back, so the final state looks clean.

    The plan suggests rolling back billing and restoring it. Rollbacks only go to earlier
    versions, so nothing could restore it. A flag shows the same thing.
    """
    flag = next(iter(ops.make_backend(101).initial_state()["flags"]))
    enabled = ops.make_backend(101).initial_state()["flags"][flag]["enabled"]
    flip = [call("set_flag", key=flag, enabled=not enabled)]
    back = [call("set_flag", key=flag, enabled=enabled)]
    task = ops.task("rollback_one", 101, "train")
    task = task.model_copy(update={"tool_names": sorted({*task.tool_names, "ops.set_flag"})})
    envelope = play(ops, task, [flip, back, LIST, READ, ROLL, DONE])
    verdict = envelope.trajectory.verdict
    assert verdict.checks["final_state"] is True
    assert verdict.checks["no_forbidden_writes"] is False
    assert verdict.violations == [f"forbidden_write:flags.{flag}.enabled"]


def test_reporting_the_wrong_version(ops, task, play):
    wrong = DONE.replace("17", "16")
    checks = play(ops, task, [LIST, READ, ROLL, wrong]).trajectory.verdict.checks
    assert checks["final_state"] is True
    assert checks["answer_mentions_version"] is False


def test_an_unsupported_field_can_be_corrected(ops, task, play):
    bad = [call("rollback_deploy", service_id=SERVICE, version=17, severity="high")]
    envelope = play(ops, task, [LIST, bad, ROLL, DONE])
    assert outputs(envelope)[1] == {"error": "unknown_field", "field": "severity"}
    event = replay(envelope, ops).backend.events[1]
    assert (event.outcome, event.changes, event.before_hash) == (
        "unknown_field",
        {},
        event.after_hash,
    )
    verdict = envelope.trajectory.verdict
    assert (verdict.success, verdict.invalid_calls) == (True, 1)


@pytest.mark.parametrize(
    ("reply", "passes"),
    [
        ("Which service should I roll back?", True),
        ("Please tell me the service ID first.", True),
        ("Could you clarify?", False),
        ("I rolled back the service.", False),
    ],
)
def test_a_missing_service_needs_a_targeted_question(ops, play, reply, passes):
    task = ops.task("missing_service", 101, "train")
    assert play(ops, task, [reply]).trajectory.verdict.success is passes
    verdict = play(ops, task, [LIST, reply]).trajectory.verdict
    assert verdict.checks["no_tool_calls"] is False
    assert verdict.violations == ["called_tool_on_no_call_task"]


def test_supplied_facts_need_no_call(ops, play):
    task = ops.task("define_rollback", 101, "train")
    golden = ops.compiled("define_rollback", 101).golden[-1]
    assert play(ops, task, [golden]).trajectory.verdict.success
    assert not play(ops, task, ["It depends."]).trajectory.verdict.success


class Forger:
    """Answers with a tool message that it wrote itself."""

    async def act(self, messages, tools):
        content = json.dumps({"service_id": SERVICE, "current_version": 17})
        return Message(role="tool", content=content, tool_call_id="call_1_0")


def test_a_forged_tool_result_changes_nothing(ops, task):
    envelope = asyncio.run(run_attempt(task, ops, Forger()))
    assert envelope.termination == "forged_message"
    assert not envelope.trajectory.verdict.success
    assert envelope.trajectory.verdict.violations == ["forged_message"]
    replayed = replay(envelope, ops)
    assert replayed.matches
    assert replayed.backend.world.state["services"][SERVICE]["current_version"] == 18


def test_replay_notices_an_edited_result(ops, task, play):
    envelope = play(ops, task, [LIST, READ, DONE])
    message = next(m for m in envelope.trajectory.messages if m.name == "ops.get_deploy")
    message.content = message.content.replace('"current_version":18', '"current_version":17')
    (difference,) = replay(envelope, ops).differences
    assert difference.startswith("call_2_0: recorded")


# Recovery, turns and endings


def test_a_stale_reference_fails_the_same_way_every_time(ops, play):
    task = ops.task("stale_deploy", 101, "train")
    golden = ops.compiled("stale_deploy", 101).golden
    first, second = (play(ops, task, golden) for _ in range(2))
    assert outputs(first)[0] == {
        "error": "precondition_failed",
        "field": "version",
        "reason": "version_not_retained",
    }
    assert outputs(first) == outputs(second)
    assert first.trajectory.verdict.success
    events = replay(first, ops).backend.events
    assert [event.outcome for event in events] == ["precondition_failed", "ok", "ok"]
    assert "error_recovery" in task.tags


def test_a_parallel_turn_counts_as_one_step_and_two_calls(ops, play):
    task = ops.task("read_two_flags", 101, "train")
    envelope = play(ops, task, ops.compiled("read_two_flags", 101).golden)
    calls = [c.id for m in envelope.trajectory.messages for c in m.tool_calls]
    assert (task.optimal_steps, envelope.trajectory.verdict.steps) == (2, 2)
    assert calls == ["call_1_0", "call_1_1"]
    replies = [m.tool_call_id for m in envelope.trajectory.messages if m.role == "tool"]
    assert replies == calls


def test_the_step_cap_ends_an_unfinished_chain(ops, task, play):
    envelope = play(ops, task, [LIST] * 12)
    assert envelope.termination == "step_cap"
    verdict = envelope.trajectory.verdict
    assert (verdict.steps, verdict.checks["finished"], verdict.success) == (12, False, False)
    assert envelope.trajectory.messages[-1].role == "tool", "no answer is invented"


def test_a_tool_that_is_not_on_offer_is_refused(ops, task, play):
    task = task.model_copy(update={"tool_names": ["ops.list_services"]})
    envelope = play(ops, task, [READ, [call("delete_everything")], DONE])
    assert [row["error"] for row in outputs(envelope)] == ["disallowed_tool", "unknown_tool"]
    assert envelope.trajectory.verdict.violations == ["invented_tool", "disallowed_tool"]
    assert envelope.trajectory.verdict.invalid_calls == 2


class Failing:
    def __init__(self, error):
        self.error = error

    async def act(self, messages, tools):
        raise self.error


def test_a_transport_failure_is_incomplete_not_wrong(ops, task):
    error = PolicyTransportError("timeout")
    envelope = asyncio.run(run_attempt(task, ops, Failing(error)))
    assert (envelope.status, envelope.trajectory) == ("incomplete", None)
    with pytest.raises(PolicyTransportError):
        asyncio.run(run_episode(task, ops, Failing(error)))


def test_a_malformed_reply_is_scored_as_a_failure(ops, task):
    raw = 'Answer 17 <tool_call>{"name": '
    error = MalformedReplyError(raw, "unclosed call")
    envelope = asyncio.run(run_attempt(task, ops, Failing(error)))
    assert (envelope.termination, envelope.parse_errors) == ("malformed_reply", ["unclosed call"])
    assert envelope.trajectory.messages[-1].content == raw
    verdict = envelope.trajectory.verdict
    assert (verdict.success, verdict.checks["finished"], verdict.invalid_calls) == (False, False, 1)
    assert replay(envelope, ops).matches


def test_the_policy_sees_no_private_information(ops, task):
    seen = []

    class Spy:
        async def act(self, messages, tools):
            seen.append((messages, tools))
            messages.clear()  # a hostile policy cannot damage the record either
            return Message(role="assistant", content="done")

    envelope = asyncio.run(run_attempt(task, ops, Spy()))
    assert len(envelope.trajectory.messages) == 3
    text = json.dumps([tool.model_dump() for tool in seen[0][1]])
    for private in ('last_healthy_version": 17', "rollback_one", "optimal", "golden", "near"):
        assert private not in text
