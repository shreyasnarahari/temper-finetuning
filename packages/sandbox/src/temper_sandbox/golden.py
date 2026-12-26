"""Recorded golden episodes.

    python -m temper_sandbox.golden write   # record new fixtures, then review the diff
    python -m temper_sandbox.golden check   # replay the stored ones

Tests only ever check. Recording inside a test would accept whatever the code does today.
"""

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Literal

from .core.episode import run_attempt
from .core.records import Message, Record
from .core.scripted import ScriptedPolicy, to_message
from .core.splits import RANGES, Split
from .core.storage import read_jsonl, write_jsonl
from .domains import DOMAINS, load_domain

FIXTURE_VERSION = 1
FIRST = ("ops", "rollback_one", 101)


class GoldenFixture(Record):
    """Everything needed to notice a change in a tool, a world or the verifier."""

    fixture_version: Literal[1] = FIXTURE_VERSION
    task_id: str
    split: Split
    instruction: str
    initial_snapshot_hash: str
    assistant_turns: list[Message]
    expected_tool_results: list[Any]
    allowed_mutations: list[str]
    expected_checks: dict[str, bool]
    final_snapshot_hash: str


def fixture_path(domain: str) -> Path:
    return Path(__file__).parent / "domains" / domain / "golden.jsonl"


def record(domain_name: str, template: str, seed: int, split: Split) -> GoldenFixture:
    domain = load_domain(domain_name)
    task, compiled = domain.task(template, seed, split), domain.compiled(template, seed)
    turns = [to_message(domain, turn) for turn in compiled.golden]
    envelope = asyncio.run(run_attempt(task, domain, ScriptedPolicy(turns)))
    assert envelope.trajectory is not None and envelope.final_snapshot_hash is not None
    return GoldenFixture(
        task_id=task.task_id,
        split=split,
        instruction=task.instruction,
        initial_snapshot_hash=envelope.initial_snapshot_hash,
        assistant_turns=turns,
        expected_tool_results=[
            json.loads(m.content or "") for m in envelope.trajectory.messages if m.role == "tool"
        ],
        allowed_mutations=sorted([*compiled.case.writes, *compiled.case.optional]),
        expected_checks=envelope.trajectory.verdict.checks,
        final_snapshot_hash=envelope.final_snapshot_hash,
    )


def check(fixture: GoldenFixture) -> list[str]:
    """Replay the stored turns and list every difference."""
    domain_name, template, seed = fixture.task_id.split("/")
    domain = load_domain(domain_name)
    task = domain.task(template, int(seed), fixture.split)
    policy = ScriptedPolicy(fixture.assistant_turns)
    envelope = asyncio.run(run_attempt(task, domain, policy))
    assert envelope.trajectory is not None
    results = [
        json.loads(m.content or "") for m in envelope.trajectory.messages if m.role == "tool"
    ]
    pairs = {
        "instruction": (fixture.instruction, task.instruction),
        "initial snapshot": (fixture.initial_snapshot_hash, envelope.initial_snapshot_hash),
        "tool results": (fixture.expected_tool_results, results),
        "checks": (fixture.expected_checks, envelope.trajectory.verdict.checks),
        "final snapshot": (fixture.final_snapshot_hash, envelope.final_snapshot_hash),
        "success": (True, envelope.trajectory.verdict.success),
    }
    return [f"{fixture.task_id}: {k} changed" for k, (old, new) in pairs.items() if old != new]


def main() -> int:
    if sys.argv[1:] not in (["write"], ["check"]):
        print(__doc__)
        return 2
    problems: list[str] = []
    for name in DOMAINS:
        split: Split = "heldout" if name == "pr_review" else "train"
        if sys.argv[1] == "write":
            start = RANGES[split].start + FIRST[2]
            templates = sorted(load_domain(name).templates)
            write_jsonl(fixture_path(name), [record(name, t, start, split) for t in templates])
        problems += [p for f in read_jsonl(fixture_path(name), GoldenFixture) for p in check(f)]
    print("\n".join(problems) or "all golden fixtures match")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
