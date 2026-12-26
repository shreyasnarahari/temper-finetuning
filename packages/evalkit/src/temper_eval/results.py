"""One row per scored attempt, stored under a unique key so that a run can resume."""

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict
from temper_sandbox.core.hashing import canonical_json
from temper_sandbox.core.records import CallPolicy
from temper_sandbox.core.storage import AttemptEnvelope
from temper_sandbox.domains import load_domain

Mode = Literal["greedy", "sampled"]
Key = tuple[str, Mode, int]  # task ID, decode mode, attempt slot

# Their arguments are search text, so more than one value is right.
OPEN_ENDED_TOOLS = frozenset(
    {
        "triage.search_tickets",
        "research.search_corpus",
        "coding.search_code",
        "incident.grep_logs",
    }
)


class AttemptRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    suite_id: str
    suite: str
    sandbox_hash: str
    task_id: str
    mode: Mode
    slot: int
    seed: int
    model_id: str
    traj_id: str
    call_policy: CallPolicy
    tags: list[str]
    termination: str
    success: bool
    failed_checks: list[str]
    violations: list[str]
    steps: int
    optimal_steps: int
    attempted_calls: int
    invalid_calls: int
    invented_calls: int
    exact_calls: int
    eligible_calls: int
    tokens_in: int
    tokens_out: int
    parse_errors: list[str]

    @property
    def key(self) -> Key:
        return self.task_id, self.mode, self.slot


def canonical_calls(envelope: AttemptEnvelope) -> tuple[int, int]:
    """(golden calls made exactly, golden calls that have one right form)."""
    task = envelope.task
    domain = load_domain(task.domain)
    if domain.templates[task.template].kind not in ("single", "parallel"):
        return 0, 0
    golden = [
        canonical_json([domain.qualified(item.tool), item.args])
        for turn in domain.compiled(task.template, task.seed).golden
        if not isinstance(turn, str)
        for item in turn
        if domain.qualified(item.tool) not in OPEN_ENDED_TOOLS
    ]
    assert envelope.trajectory is not None
    made = {
        canonical_json([call.name, call.arguments])
        for message in envelope.trajectory.messages
        for call in message.tool_calls
    }
    return sum(call in made for call in golden), len(golden)


def summarize(
    envelope: AttemptEnvelope, *, suite_id: str, suite: str, mode: Mode, slot: int, seed: int
) -> AttemptRow:
    trajectory = envelope.trajectory
    if trajectory is None:
        raise ValueError(f"{envelope.task.task_id} is incomplete and cannot be scored")
    task, verdict = envelope.task, trajectory.verdict
    calls = sum(len(message.tool_calls) for message in trajectory.messages)
    replies = [json.loads(m.content or "{}") for m in trajectory.messages if m.role == "tool"]
    invented = sum(isinstance(r, dict) and r.get("error") == "unknown_tool" for r in replies)
    malformed = envelope.termination == "malformed_reply"
    exact, eligible = canonical_calls(envelope)
    return AttemptRow(
        suite_id=suite_id,
        suite=suite,
        sandbox_hash=trajectory.sandbox_hash,
        task_id=task.task_id,
        mode=mode,
        slot=slot,
        seed=seed,
        model_id=envelope.model_id,
        traj_id=trajectory.traj_id,
        call_policy=task.call_policy,
        tags=task.tags,
        termination=envelope.termination or "",
        success=verdict.success,
        failed_checks=sorted(name for name, passed in verdict.checks.items() if not passed),
        violations=verdict.violations,
        steps=verdict.steps,
        optimal_steps=task.optimal_steps,
        attempted_calls=calls + malformed,
        invalid_calls=verdict.invalid_calls,
        invented_calls=invented,
        exact_calls=exact,
        eligible_calls=eligible,
        tokens_in=trajectory.tokens_in,
        tokens_out=trajectory.tokens_out,
        parse_errors=envelope.parse_errors,
    )


class ResultStore:
    """SQLite on a local disk. One file per run, with the full envelope beside each row."""

    def __init__(self, path: Path, identity: dict[str, str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS identity (document TEXT NOT NULL)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS attempts (task_id TEXT, mode TEXT, slot INTEGER, "
                "row TEXT NOT NULL, envelope TEXT NOT NULL, PRIMARY KEY (task_id, mode, slot))"
            )
            saved = db.execute("SELECT document FROM identity").fetchone()
            document = canonical_json(identity)
            if saved is None:
                db.execute("INSERT INTO identity VALUES (?)", (document,))
            elif saved[0] != document:
                raise ValueError(f"{path} belongs to another run: {saved[0]}")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self._path, timeout=30)
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, row: AttemptRow, envelope: AttemptEnvelope) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO attempts VALUES (?,?,?,?,?)",
                (*row.key, row.model_dump_json(), envelope.model_dump_json()),
            )

    def rows(self) -> list[AttemptRow]:
        with self._connect() as db:
            found = db.execute("SELECT row FROM attempts ORDER BY task_id, mode, slot").fetchall()
        return [AttemptRow.model_validate_json(text) for (text,) in found]

    def envelope(self, key: Key) -> AttemptEnvelope:
        with self._connect() as db:
            found = db.execute(
                "SELECT envelope FROM attempts WHERE task_id=? AND mode=? AND slot=?", key
            ).fetchone()
        if found is None:
            raise KeyError(key)
        return AttemptEnvelope.model_validate_json(found[0])


def expected_keys(task_ids: Iterable[str], greedy: int, sampled: int) -> set[Key]:
    keys: set[Key] = set()
    for task_id in task_ids:
        keys |= {(task_id, "greedy", slot) for slot in range(greedy)}
        keys |= {(task_id, "sampled", slot) for slot in range(sampled)}
    return keys
