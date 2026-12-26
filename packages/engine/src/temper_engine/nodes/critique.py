"""Explicit rules for rows that reach the right state in a way nobody should learn from.

Failed attempts are examined too. Their findings are kept as diagnostics.
"""

import json
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from itertools import pairwise

from temper_sandbox.core.answers import mentions
from temper_sandbox.core.domain import SandboxDomain
from temper_sandbox.core.hashing import canonical_json
from temper_sandbox.core.records import Message, TranscriptError, validate_transcript
from temper_sandbox.core.storage import AttemptEnvelope
from temper_sandbox.domains import load_domain

from ..engine import Engine, State, attempt_name
from ..store import Key
from .verify import batch_keys

MAX_IDENTICAL_CALLS = 2
# Names that exist only in our records. A model that writes one has seen something it should not.
PRIVATE_NAMES = (
    "optimal_steps",
    "call_policy",
    "sandbox_hash",
    "initial_snapshot_hash",
    "final_snapshot_hash",
    "no_forbidden_writes",
    "forbidden_write",
    "called_tool_on_no_call_task",
)
_MARKUP = re.compile(r"<\||\|>|\[/?(?:TOOL_CALLS|ARGS|TOOL_RESULTS|THINK|INST)\]")
_IDENTIFIER = re.compile(r"[\d_/.-]")


def entity_ids(state: Mapping) -> set[str]:
    """Keys of the world's tables that look like identifiers, not like ordinary words."""
    return {
        key
        for table in state.values()
        if isinstance(table, Mapping)
        for key in table
        if _IDENTIFIER.search(key)
    }


def _succeeded(result: Message) -> bool:
    value = json.loads(result.content or "null")
    return not (isinstance(value, dict) and "error" in value)


def ungrounded(messages: list[Message], known: set[str]) -> Iterator[str]:
    """Entity IDs that were used or reported before anything had shown them to the model."""
    results = {m.tool_call_id: m for m in messages if m.role == "tool"}
    seen: list[str] = []
    unseen = set(known)
    for message in messages:
        if message.role != "assistant":
            seen.append(message.content or "")
            continue
        shown = "\n".join(seen)
        unseen = {name for name in unseen if name not in shown or not mentions(shown, name)}
        for call in message.tool_calls:
            values = {v for v in call.arguments.values() if isinstance(v, str)}
            if _succeeded(results[call.id]):
                yield from sorted(values & unseen)
        text = message.content or ""
        yield from sorted(name for name in unseen if name in text and mentions(text, name))


def findings(envelope: AttemptEnvelope, domain: SandboxDomain) -> list[str]:
    trajectory = envelope.trajectory
    assert trajectory is not None
    messages, found = trajectory.messages, []
    try:
        validate_transcript(messages)
    except TranscriptError:
        return ["broken_call_link"]
    if envelope.termination != "final_answer":
        found.append(f"unfinished:{envelope.termination}")
    elif not (messages[-1].content or "").strip():
        found.append("missing_response")

    results = {m.tool_call_id: m.content for m in messages if m.role == "tool"}
    turns = [
        [canonical_json([call.name, call.arguments, results[call.id]]) for call in m.tool_calls]
        for m in messages
        if m.role == "assistant" and m.tool_calls
    ]
    repeats = Counter(item for turn in turns for item in turn)
    twice_in_a_row = any(first == second for first, second in pairwise(turns))
    if twice_in_a_row or max(repeats.values(), default=0) > MAX_IDENTICAL_CALLS:
        found.append("repeated_call")

    world = domain.make_backend(envelope.task.seed).initial_state()
    names = dict.fromkeys(ungrounded(messages, entity_ids(world)))
    found += [f"ungrounded_id:{name}" for name in names]

    written = "\n".join(m.content or "" for m in messages if m.role == "assistant")
    private = [name for name in (*PRIVATE_NAMES, envelope.task.task_id) if name in written]
    found += [f"leaked_private_field:{name}" for name in private]
    if _MARKUP.search(written) and envelope.termination == "final_answer":
        found.append("raw_markup")
    return found


def _examine(engine: Engine, key: Key, decision: dict) -> dict:
    if decision["traj_id"] is None or decision["disposition"] == "quarantined":
        return decision
    envelope = engine.ledger.attempt(key)
    assert envelope is not None
    found = findings(envelope, load_domain(envelope.task.domain))
    if found and decision["disposition"] is None:
        return {**decision, "disposition": "critique_rejected", "reasons": found}
    return {**decision, "flags": [*decision["flags"], *found]}


async def critique(engine: Engine, state: State) -> State:
    if engine.ledger.committed(state["batch_id"]):
        return {}
    decisions = state["decisions"]
    examined = {}
    for key in batch_keys(engine, state):
        name = attempt_name(key)
        examined[name] = _examine(engine, key, decisions[name])
    return {"decisions": examined}
