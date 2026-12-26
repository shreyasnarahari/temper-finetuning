"""Episodes share nothing, and a second process computes the same hashes."""

import asyncio
import json
import subprocess
import sys

import pytest
from temper_sandbox.core.episode import run_attempt
from temper_sandbox.core.hashing import canonical_json, stable_hash
from temper_sandbox.core.scripted import ScriptedPolicy
from temper_sandbox.core.state import snapshot_hash
from temper_sandbox.domains import DOMAINS

DIGEST = """
import asyncio, json
from temper_sandbox.core.episode import run_attempt
from temper_sandbox.core.identity import sandbox_hash
from temper_sandbox.core.scripted import ScriptedPolicy
from temper_sandbox.core.splits import RANGES
from temper_sandbox.domains import DOMAINS, load_domain

async def main():
    rows = {}
    for name in DOMAINS:
        domain, split = load_domain(name), "heldout" if name == "pr_review" else "train"
        for template in sorted(domain.templates):
            task = domain.task(template, RANGES[split].start + 21, split)
            golden = domain.compiled(template, task.seed).golden
            e = await run_attempt(task, domain, ScriptedPolicy.of(domain, golden))
            rows[task.task_id] = [e.initial_snapshot_hash, e.final_snapshot_hash, task.instruction,
                                  task.tool_names, e.trajectory.verdict.model_dump(mode="json")]
    print(json.dumps({"sandbox": sandbox_hash(), "rows": rows}, sort_keys=True))
asyncio.run(main())
"""


def test_two_processes_agree_under_different_hash_seeds():
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", DIGEST],
            env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin"},
            stdout=subprocess.PIPE,
            text=True,
        )
        for seed in ("1", "4242")
    ]
    first, second = (process.communicate(timeout=60)[0] for process in processes)
    assert len(json.loads(first)["rows"]) == 120
    assert first == second


@pytest.mark.parametrize("name", DOMAINS)
def test_interleaved_episodes_do_not_affect_each_other(name, domain_factory):
    domain = domain_factory(name)
    split, start = ("heldout", 1_200_000) if name == "pr_review" else ("train", 0)
    tasks = [domain.task(t, start + 5, split) for t in sorted(domain.templates)]

    class Yielding(ScriptedPolicy):
        async def act(self, messages, tools):
            await asyncio.sleep(0)  # let every other episode take a turn
            return await super().act(messages, tools)

    def attempt(task):
        script = domain.compiled(task.template, task.seed).golden
        return run_attempt(task, domain, Yielding.of(domain, script))

    async def together():
        return await asyncio.gather(*(attempt(task) for task in tasks))

    async def alone():
        return [await attempt(task) for task in tasks]

    assert asyncio.run(together()) == asyncio.run(alone())


@pytest.mark.parametrize("name", DOMAINS)
def test_reset_restores_everything(name, domain_factory):
    domain = domain_factory(name)
    start = 1_200_000 if name == "pr_review" else 0
    backend = domain.make_backend(start + 9)
    fresh = snapshot_hash(backend)
    template = next(
        t for t in sorted(domain.templates) if domain.compiled(t, start + 9).case.writes
    )
    domain.play(backend, domain.compiled(template, start + 9).case.plan)
    assert snapshot_hash(backend) != fresh
    assert backend.events and backend.world.clock.now() != domain.make_backend(0).world.clock.now()
    backend.reset(start + 9)
    assert (snapshot_hash(backend), backend.events, backend.turn) == (fresh, [], 0)
    backend.reset(start + 10)
    assert snapshot_hash(backend) != fresh


def test_editing_a_snapshot_does_not_touch_the_backend(domain_factory):
    backend = domain_factory("ops").make_backend(3)
    before = snapshot_hash(backend)
    backend.snapshot()["state"]["services"].clear()
    backend.initial_state()["flags"].clear()
    assert snapshot_hash(backend) == before


def test_hashes_ignore_insertion_order_but_not_types():
    assert stable_hash({"a": 1, "b": [1, 2]}) == stable_hash({"b": [1, 2], "a": 1})
    assert stable_hash({"a": 1}) != stable_hash({"a": "1"})
    assert stable_hash({"a": [1, 2]}) != stable_hash({"a": [2, 1]})
    with pytest.raises(ValueError, match="JSON compliant"):
        canonical_json({"a": float("nan")})
