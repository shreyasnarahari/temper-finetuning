"""The model-free path from sandbox to policy to score."""

import asyncio

import pytest
from temper_engine.policy import FakePolicy
from temper_eval.metrics import success_rate
from temper_eval.stats import paired_bootstrap
from temper_sandbox.core.clock import FakeClock
from temper_sandbox.core.hashing import canonical_json
from temper_sandbox.core.records import Message, ToolCall
from temper_sandbox.core.rng import make_rng
from temper_sandbox.core.state import EmptyBackend, snapshot_hash

TURN = Message(
    role="assistant",
    tool_calls=[ToolCall(id="call_0_0", name="ops.list_services", arguments={"limit": 5})],
)


def test_an_empty_backend_serializes_identically_twice():
    first, second = EmptyBackend(seed=7), EmptyBackend(seed=7)
    assert canonical_json(first.snapshot()) == canonical_json(second.snapshot())
    assert snapshot_hash(first) == snapshot_hash(second)
    second.reset(8)
    assert snapshot_hash(first) != snapshot_hash(second)


def test_rng_streams_are_reproducible_and_independent():
    assert make_rng(1, "a").random() == make_rng(1, "a").random()
    assert make_rng(1, "a").random() != make_rng(1, "b").random()


def test_fake_clock_moves_only_when_told():
    clock = FakeClock()
    before = clock.now()
    assert clock.now() == before
    assert (clock.advance(90) - before).total_seconds() == 90
    with pytest.raises(ValueError, match="backwards"):
        clock.advance(-1)


def test_fake_policy_returns_one_canonical_turn():
    policy = FakePolicy([TURN])
    reply = asyncio.run(policy.act([Message(role="user", content="List services")], []))
    assert reply == TURN
    assert reply is not TURN
    with pytest.raises(IndexError):
        asyncio.run(policy.act([], []))


def test_fake_policy_rejects_other_roles():
    with pytest.raises(ValueError, match="assistant"):
        FakePolicy([Message(role="user", content="hi")])


def test_known_vectors_score_correctly():
    candidate, baseline = [True, True, False, True], [True, False, False, False]
    assert success_rate(candidate) == 0.75
    assert success_rate(baseline) == 0.25
    tasks = [f"t{index}" for index in range(4)]
    left, right = (dict(zip(tasks, map(float, v), strict=True)) for v in (candidate, baseline))
    assert paired_bootstrap(left, right).difference == 50


@pytest.mark.parametrize("bad", [[], [1, 0]])
def test_scoring_rejects_bad_vectors(bad):
    with pytest.raises((ValueError, TypeError)):
        success_rate(bad)
