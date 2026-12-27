"""05A: every attempt has a fixed key and seed, and a restart can only fill holes."""

import asyncio
import sqlite3

import httpx
import pytest
from policykit import PARENT, Script, VllmLike, fill, four_branches, schedule_of, triage
from temper_engine.dataset import write_manifest, write_shards
from temper_engine.llm import ChatEndpoint
from temper_engine.overlap import EvaluationIndex
from temper_sandbox.core.errors import PolicyTransportError
from temper_sandbox.core.splits import SplitError
from temper_sandbox.domains import load_domain
from temper_train.data.policy_samples import (
    LoadingTrace,
    SampleError,
    SampleStore,
    Slot,
    eligible_tasks,
    loading_problems,
    observe_server,
    report,
    sample,
)
from trainkit import _episode, toy_families

TASKS = [load_domain("triage").task(name, 7, "train") for name in ("read_owner", "find_ticket")]
TASKS.append(load_domain("ops").task("flag_value", 7, "train"))


def golden(slot):
    domain = load_domain(slot.task_id.split("/")[0])
    _, template, seed = slot.task_id.split("/")
    return Script(domain, domain.compiled(template, int(seed)).golden)


def test_the_schedule_is_complete_before_anything_is_sent(tmp_path):
    schedule = schedule_of(*TASKS)
    store = SampleStore(tmp_path / "s.sqlite", schedule)
    seeds = store.seeds()
    assert len(seeds) == len(set(seeds.values())) == 12
    assert set(store.statuses().values()) == {"pending"}
    # The same inputs give the same schedule, in any order of the tasks.
    assert schedule_of(*TASKS[::-1]).revision == schedule.revision
    for change in ({"seed": 1}, {"temperature": 0.7}, {"parent": PARENT + "x"}, {"attempts": 3}):
        other = schedule_of(*TASKS, **change)
        assert other.revision != schedule.revision
        with pytest.raises(SampleError, match="needs a new file"):
            SampleStore(tmp_path / "s.sqlite", other)


def test_only_open_slots_are_asked_again(tmp_path):
    """Nine complete, one failed, one lost with its client and one never started."""
    path = tmp_path / "s.sqlite"
    store = SampleStore(path, schedule_of(*TASKS))
    slots = sorted(store.seeds())
    failed, flying, pending = slots[9:]

    async def interrupted():
        def policy(slot, seed, observe):
            if slot == failed:
                return Script(None, [PolicyTransportError("HTTP 503")])
            return golden(slot)

        store.open_handle("old")
        for slot in slots[:10]:
            await _one(store, slot, policy, "old")
        store.launch(flying, "old")  # the client died while this one was running

    asyncio.run(interrupted())
    found = store.statuses()
    assert [found[s] for s in slots[9:]] == ["retryable", "in_flight", "pending"]
    assert sum(status == "complete" for status in found.values()) == 9
    assert store.todo() == [failed, pending], "a live client still owns its slot"
    before = store.attempts()
    store.close()

    store = SampleStore(path)
    assert store.open_handles() == ["old"]
    store.reconcile("old")
    assert store.todo() == [failed, flying, pending]
    asked = []

    def policy(slot, seed, observe):
        asked.append((slot, seed))
        return golden(slot)

    assert asyncio.run(sample(store, policy, "new")) == 3
    assert sorted(slot for slot, _ in asked) == [failed, flying, pending]
    assert dict(asked).items() <= store.seeds().items()
    after = store.attempts()
    assert len(after) == 12 and {k: after[k] for k in before} == before

    window = report(store, seconds=60, hourly_usd=6, previous=set(before))
    assert window["attempts_per_minute"] == 3
    assert window["usd_per_task"] == 0.1
    digest = store.digest()
    assert asyncio.run(sample(store, policy, "again")) == 0
    idle = report(store, seconds=0.001, hourly_usd=6, previous=set(after))
    assert idle["attempts_per_minute"] == 0 and idle["usd_per_task"] is None
    wrong = after[slots[0]].model_copy(update={"raw_turns": ["another answer"]})
    assert store.record(slots[0], wrong) is False
    assert store.digest() == digest


async def _one(store, slot, policy, handle):
    from temper_sandbox.core.episode import run_attempt

    task = store.tasks[slot.task_id]
    launch = store.launch(slot, handle)
    envelope = await run_attempt(
        task,
        load_domain(task.domain),
        policy(slot, 0, None),
        model_id=store.schedule.parent,
        sample_index=slot.number,
        source="policy",
    )
    if envelope.trajectory is None:
        store.fail(launch, "transport", envelope.failure)
    else:
        store.record(slot, envelope)


def test_stored_attempts_cannot_be_edited_or_misfiled(tmp_path):
    store = SampleStore(tmp_path / "s.sqlite", schedule_of(*TASKS))
    asyncio.run(sample(store, lambda slot, seed, observe: golden(slot), "c"))
    slots = sorted(store.seeds())
    with pytest.raises(sqlite3.IntegrityError, match="never edited"):
        store._db.execute("UPDATE attempts SET envelope = ''")
    with pytest.raises(sqlite3.IntegrityError, match="never deleted"):
        store._db.execute("DELETE FROM attempts")
    with pytest.raises(SampleError, match="another task, checkpoint or slot"):
        store.record(slots[1], store.attempts()[slots[0]])


def test_a_slot_is_given_up_after_its_retries(tmp_path):
    task, scripts = four_branches()
    scripts[3] = [PolicyTransportError("HTTP 502")]
    store = fill(tmp_path / "s.sqlite", {task.task_id: (task, scripts)}, retries=2, rounds=2)
    assert store.statuses()[Slot(task.task_id, 3)] == "retryable"
    assert store.resolved_tasks() == []
    store = fill(tmp_path / "t.sqlite", {task.task_id: (task, scripts)}, retries=2, rounds=4)
    assert store.statuses()[Slot(task.task_id, 3)] == "lost"
    assert store.resolved_tasks() == [task.task_id]
    found = report(store)
    assert found["fully_sampled_tasks"] == 0, "three answers are not a histogram entry"
    assert found["launches"] == 6 and found["repeated_launches"] == 2


def test_the_report_counts_only_fully_sampled_tasks(tmp_path):
    task, scripts = four_branches()
    other, more = four_branches(seed=12)
    more[0] = [PolicyTransportError("HTTP 503")]
    store = fill(
        tmp_path / "s.sqlite", {task.task_id: (task, scripts), other.task_id: (other, more)}
    )
    found = report(store, seconds=60, hourly_usd=0.77)
    assert found["slots"] == {"complete": 7, "retryable": 1}
    assert found["successes_per_task"] == {"0": 0, "1": 0, "2": 1, "3": 0, "4": 0}
    assert found["fully_sampled_tasks"] == found["mixed_tasks"] == 1
    assert found["endings"] == {"final_answer": 5, "malformed_reply": 2}
    assert found["invalid_calls"]["count"] == 2
    assert found["attempts_per_minute"] == 7.0
    assert found["usd"] == pytest.approx(0.0128, abs=1e-4)


def test_only_distinct_training_tasks_are_eligible(tmp_path):
    rows = [_episode("triage", "read_owner", seed) for seed in (3, 4, 5)]
    twin = rows[0].model_copy(deep=True)
    twin.trajectory.traj_id = "f" * 64
    files = write_shards(
        [*rows, twin], tmp_path, "traj", source="teacher", license="unlicensed-internal"
    )
    write_manifest(tmp_path, {"files": [f.model_dump(mode="json") for f in files]})
    seen = EvaluationIndex([("suite", "x", rows[1].task.instruction)])
    tasks, dropped = eligible_tasks(tmp_path, seen, exclude=[rows[2].task.task_id])
    assert [task.task_id for task in tasks] == [rows[0].task.task_id]
    assert dropped == {
        "another_trajectory_of_a_task": 1,
        "overlaps_evaluation": 1,
        "excluded_by_name": 1,
    }


def test_an_evaluation_task_stops_the_schedule(tmp_path):
    row = _episode("triage", "read_owner", 3)
    dev = load_domain("triage").task("read_owner", 1_000_003, "dev")
    row = row.model_copy(update={"task": dev})
    files = write_shards([row], tmp_path, "traj", source="teacher", license="x")
    write_manifest(tmp_path, {"files": [f.model_dump(mode="json") for f in files]})
    with pytest.raises(SplitError, match="cannot be trained on"):
        eligible_tasks(tmp_path, EvaluationIndex([]))


def test_the_loading_test_notices_another_server():
    _, _, compiled = triage()
    trace = LoadingTrace(
        task_id="triage/create_and_route/1000003",
        base="mistralai/x@" + "e" * 40,
        adapter="sft-ministral3-14b-r32@" + "a" * 40,
        prompt_ids_sha256="1" * 64,
        declarations_sha256="2" * 64,
        terminators=("</s>",),
        replies=(str(compiled.golden[-1]),),
    )
    assert loading_problems(trace, trace) == []
    for change in (
        {"base": "other@" + "e" * 40},
        {"adapter": "sft-ministral3-14b-r32@" + "b" * 40},
        {"prompt_ids_sha256": "3" * 64},
        {"declarations_sha256": "3" * 64},
        {"terminators": ("</s>", "x")},
        {"replies": ("something else",)},
    ):
        (problem,) = loading_problems(trace, trace.model_copy(update=change))
        assert next(iter(change)) in problem
    bare = trace.model_copy(update={"adapter": None})
    assert any("bare base model" in problem for problem in loading_problems(bare, bare))


# The live loading test, against a server that is not what it says


def observed(server, family):
    task = load_domain("triage").task("read_owner", 1_000_003, "dev")

    async def ask():
        transport = httpx.MockTransport(server)
        async with ChatEndpoint("http://host/v1", "sft", transport=transport) as endpoint:
            return await observe_server(endpoint, family, "org/base@1", task)

    return asyncio.run(ask())


def test_the_live_check_reads_adapter_prompt_and_replies(tmp_path):
    family = toy_families(tmp_path)["ministral-3-14b"]
    ticket = load_domain("triage").compiled("read_owner", 1_000_003).golden[0][0].args["ticket_id"]
    replies = [f'[TOOL_CALLS]triage__get_ticket[ARGS]{{"ticket_id": "{ticket}"}}', "Answer: x"]
    found = observed(VllmLike(family, replies), family)
    assert found.adapter == "sft@" + "a" * 40 and found.replies == tuple(replies)
    assert loading_problems(found, observed(VllmLike(family, replies), family)) == []
    other = observed(VllmLike(family, [replies[0], "Answer: y"]), family)
    assert len(loading_problems(found, other)) == 1
    bare = observed(VllmLike(family, replies, adapter=None), family)
    assert bare.adapter is None and any("bare base" in p for p in loading_problems(found, bare))
    with pytest.raises(SampleError, match="another prompt"):
        observed(VllmLike(family, replies, extra_token=True), family)


def test_schedule_is_hashed_once_per_client(tmp_path, monkeypatch):
    schedule = schedule_of(*TASKS)
    store = SampleStore(tmp_path / "s.sqlite", schedule)
    calls = []
    revision = type(schedule).revision.fget

    def counted(self):
        calls.append(self)
        return revision(self)

    monkeypatch.setattr(type(schedule), "revision", property(counted))
    assert asyncio.run(sample(store, lambda slot, seed, observe: golden(slot), "client")) == 12
    assert len(calls) == 1
