import pytest
from pydantic import ValidationError
from temper_sandbox.core.records import (
    Message,
    PreferencePair,
    Task,
    ToolCall,
    ToolSpec,
    TranscriptError,
    Verdict,
    validate_transcript,
)

CALL = ToolCall(id="call_1_0", name="ops.get_flag", arguments={"key": "a"})
TASK = {
    "task_id": "ops/rollback_one/101",
    "domain": "ops",
    "template": "rollback_one",
    "split": "train",
    "instruction": "Do it.",
    "seed": 101,
    "call_policy": "must_call",
    "tool_names": ["ops.get_flag"],
    "optimal_steps": 4,
}


def said(text="ok", *calls):
    return Message(role="assistant", content=text, tool_calls=list(calls))


def result(call_id):
    return Message(role="tool", content="{}", tool_call_id=call_id, name="ops.get_flag")


def test_a_complete_transcript_is_accepted():
    second = CALL.model_copy(update={"id": "call_1_1"})
    validate_transcript([said(None, CALL, second), result("call_1_0"), result("call_1_1"), said()])


@pytest.mark.parametrize(
    ("messages", "reason"),
    [
        ([result("call_1_0")], "orphan"),
        ([said(None, CALL), result("call_1_0"), result("call_1_0")], "duplicate reply"),
        ([said(None, CALL), said()], "no reply"),
        ([said(None, CALL)], "no reply"),
        ([said(None, CALL), result("call_1_0"), said(None, CALL)], "used twice"),
        (
            [said(None, CALL, CALL.model_copy(update={"id": "call_1_1"})), result("call_1_1")],
            "out of order",
        ),
    ],
)
def test_impossible_transcripts_are_rejected(messages, reason):
    with pytest.raises(TranscriptError, match=reason):
        validate_transcript(messages)


@pytest.mark.parametrize(
    "fields",
    [
        {"role": "assistant", "content": "x", "tool_call_id": "call_1_0"},
        {"role": "tool", "content": "x"},
        {"role": "tool", "tool_call_id": "call_1_0"},
        {"role": "user", "content": "x", "tool_calls": [CALL.model_dump()]},
        {"role": "user", "content": "x", "thinking": "hm"},
        {"role": "user"},
        {"role": "assistant", "content": "x", "extra": 1},
    ],
)
def test_message_fields_must_match_the_role(fields):
    with pytest.raises(ValidationError):
        Message.model_validate(fields)


def test_mutable_defaults_are_not_shared():
    first, second = said(), said()
    first.tool_calls.append(CALL)
    assert second.tool_calls == []


@pytest.mark.parametrize(
    "change",
    [
        {"task_id": "ops/rollback_one/102"},
        {"optimal_steps": 13},
        {"optimal_steps": 0},
        {"tool_names": []},
        {"tool_names": ["ops.get_flag", "ops.get_flag"]},
        {"split": "validation"},
    ],
)
def test_impossible_tasks_are_rejected(change):
    Task.model_validate(TASK)
    with pytest.raises(ValidationError):
        Task.model_validate({**TASK, **change})


@pytest.mark.parametrize("checks", [{}, {"final_state": False, "finished": True}])
def test_success_requires_every_check(checks):
    with pytest.raises(ValidationError, match="success is impossible"):
        Verdict(success=True, checks=checks, steps=1, invalid_calls=0)


def test_tool_names_carry_their_domain():
    fields = {"description": "d", "parameters": {}, "mutates": False}
    with pytest.raises(ValidationError, match="not qualified"):
        ToolSpec(name="ops.get_flag", domain="triage", **fields)


def test_pairs_need_different_continuations():
    with pytest.raises(ValidationError, match="identical"):
        PreferencePair(
            pair_id="p",
            task_id="t",
            prompt=[Message(role="user", content="x")],
            chosen=[said("a")],
            rejected=[said("a")],
            reason="no_call",
            source="policy",
        )
