"""Envelopes survive JSON Lines and Parquet without losing a type or a null."""

import asyncio

import pytest
from pydantic import ValidationError
from temper_sandbox.core.domain import call
from temper_sandbox.core.episode import run_attempt, trajectory_id
from temper_sandbox.core.errors import MalformedReplyError, PolicyTransportError
from temper_sandbox.core.records import Message, PreferencePair, ToolCall
from temper_sandbox.core.storage import (
    AttemptEnvelope,
    PairEnvelope,
    read_jsonl,
    read_parquet,
    write_jsonl,
    write_parquet,
)

FORMATS = {"jsonl": (write_jsonl, read_jsonl), "parquet": (write_parquet, read_parquet)}
ODD = {"null": None, "nested": {"list": [1, 2.5, "ü", {"deep": True}]}, "empty": {}, "key": "x"}


class Odd:
    """Two calls with awkward arguments and separate thinking, then an answer."""

    def __init__(self):
        self.usage = (120, 34)
        self.raw_turns = ["raw one", "raw two"]
        self.turn = 0

    async def act(self, messages, tools):
        self.turn += 1
        if self.turn > 1:
            return Message(role="assistant", content="done", thinking="that was odd")
        calls = [ToolCall(id="z", name="ops.get_flag", arguments=ODD)]
        calls.append(ToolCall(id="a", name="ops.get_flag", arguments={"key": "17"}))
        return Message(role="assistant", content=None, tool_calls=calls, thinking="hm")


class Failing:
    def __init__(self, error):
        self.error = error

    async def act(self, messages, tools):
        raise self.error


@pytest.fixture
def envelopes(domain_factory, play):
    ops = domain_factory("ops")
    task = ops.task("rollback_one", 101, "train")

    def attempt(policy, index):
        return asyncio.run(run_attempt(task, ops, policy, sample_index=index))

    return [
        play(ops, task, ops.compiled("rollback_one", 101).golden),
        attempt(Odd(), 1),
        attempt(Failing(MalformedReplyError("<bad", "unclosed")), 2),
        attempt(Failing(PolicyTransportError("timeout")), 3),
    ]


@pytest.mark.parametrize("name", sorted(FORMATS))
def test_round_trip(envelopes, tmp_path, name):
    write, read = FORMATS[name]
    write(tmp_path / "attempts", envelopes)
    restored = read(tmp_path / "attempts", AttemptEnvelope)
    assert restored == envelopes
    first, second = restored[1].trajectory.messages[2].tool_calls
    assert (first.id, second.id) == ("call_1_0", "call_1_1")
    assert first.arguments == ODD
    assert first.arguments["null"] is None
    assert type(first.arguments["nested"]["list"][0]) is int
    assert second.arguments == {"key": "17"}, "a missing key does not come back as null"
    assert restored[1].trajectory.messages[2].content is None
    assert restored[1].trajectory.messages[2].thinking == "hm"
    assert (restored[3].status, restored[3].trajectory) == ("incomplete", None)


@pytest.mark.parametrize("name", sorted(FORMATS))
def test_pairs_keep_license_and_lineage(tmp_path, name):
    pair = PreferencePair(
        pair_id="p1",
        task_id="ops/rollback_one/101",
        prompt=[Message(role="user", content="x")],
        chosen=[Message(role="assistant", content="a")],
        rejected=[Message(role="assistant", content="b")],
        reason="success_vs_fail",
        source="policy",
    )
    envelope = PairEnvelope(pair=pair, license="internal", parent_ids=["t1", "t2"])
    write, read = FORMATS[name]
    write(tmp_path / "pairs", [envelope])
    assert read(tmp_path / "pairs", PairEnvelope) == [envelope]
    with pytest.raises(ValidationError):
        PairEnvelope(pair=pair, license="internal", parent_ids=[])


def test_an_incomplete_attempt_cannot_carry_a_score(envelopes):
    scored = envelopes[0].model_dump()
    with pytest.raises(ValidationError):
        AttemptEnvelope.model_validate({**scored, "status": "incomplete"})
    with pytest.raises(ValidationError):
        AttemptEnvelope.model_validate({**scored, "trajectory": None})


def test_unknown_versions_and_fields_are_refused(envelopes):
    document = envelopes[0].model_dump()
    for change in ({"schema_version": 2}, {"surprise": 1}):
        with pytest.raises(ValidationError):
            AttemptEnvelope.model_validate({**document, **change})


def test_trajectory_ids_depend_on_exactly_the_documented_key():
    base = trajectory_id("t", "m@1", 0)
    assert base == trajectory_id("t", "m@1", 0)
    others = [("u", "m@1", 0, ""), ("t", "m@2", 0, ""), ("t", "m@1", 1, ""), ("t", "m@1", 0, "x")]
    assert len({base, *(trajectory_id(*key) for key in others)}) == 5


def test_a_wrong_argument_type_is_not_coerced(domain_factory, play):
    ops = domain_factory("ops")
    task = ops.task("rollback_one", 101, "train")
    turns = [[call("rollback_deploy", service_id="svc-checkout", version="17")], "Done."]
    envelope = play(ops, task, turns)
    reply = envelope.trajectory.messages[3].content
    assert '"error":"invalid_type"' in reply and '"field":"version"' in reply
