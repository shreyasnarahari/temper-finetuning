"""Drop evaluation text and repeats. The earliest row in proposal order survives."""

from ..engine import Engine, State, attempt_name
from ..similarity import DuplicateIndex, Match
from .verify import batch_keys


async def dedupe(engine: Engine, state: State) -> State:
    """Compare with every committed or waiting row, then with earlier rows of this batch."""
    if engine.ledger.committed(state["batch_id"]):
        return {}
    committed, pending = engine.duplicates(), DuplicateIndex(engine.config.seed)
    decisions, kept = dict(state["decisions"]), []
    for key in batch_keys(engine, state):
        name = attempt_name(key)
        decision = decisions[name]
        if decision["disposition"] is not None:
            continue
        envelope = engine.ledger.attempt(key)
        assert envelope is not None and envelope.trajectory is not None
        hits = engine.evaluation.hits(envelope.trajectory.messages)
        if hits:
            reasons = [f"{hit.kind}:{hit.source}/{hit.identifier}" for hit in hits[:5]]
            decisions[name] = {**decision, "disposition": "contaminated", "reasons": reasons}
            continue
        instruction, calls = envelope.task.instruction, decision["calls_hash"]
        match: Match | None = committed.find(instruction, calls) or pending.find(instruction, calls)
        if match is not None:
            reasons = [f"{match.method}:{match.winner}:{match.similarity}"]
            decisions[name] = {**decision, "disposition": "duplicate", "reasons": reasons}
            continue
        twins = [*committed.same_calls(calls), *pending.same_calls(calls)]
        if twins:
            flags = [*decision["flags"], f"same_calls_as:{twins[0]}"]
            decisions[name] = {**decision, "flags": flags}
        pending.add(decision["traj_id"], instruction, calls)
        kept.append(decision["traj_id"])
    return {"decisions": decisions, "kept": kept}
