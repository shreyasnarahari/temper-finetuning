"""Write everything a batch decided in one transaction."""

from collections import Counter

from ..engine import Engine, State, attempt_name
from ..store import BatchResult, Candidate, Judgement
from .propose import stop_reason
from .verify import batch_keys

AUDIT_DISPOSITION = {"reject": "audit_rejected", "investigate": "audit_investigate"}


def assemble(engine: Engine, state: State) -> BatchResult:
    ledger, decisions, chosen = engine.ledger, state["decisions"], state["selection"]
    result = BatchResult(state["batch_id"], state["sequence"])
    final: dict[str, tuple[str, tuple[str, ...]]] = {}  # rows that passed every gate

    for traj_id in chosen["accepted"]:
        final[traj_id] = ("accepted", ())
    for traj_id, reason in chosen["deferred"].items():
        final[traj_id] = ("deferred", (reason,))
    for traj_id in chosen["displaced"]:
        final[traj_id] = ("deferred", ("displaced",))
    for item in state["audits"]:
        audit = ledger.audit(item["audit_id"])
        result.audits.append((audit, item["decision"]))
        for row in item["decision"]["rows"]:
            if row["decision"] != "accept":
                reasons = (audit.audit_id, *row["defects"])
                final[row["traj_id"]] = (AUDIT_DISPOSITION[row["decision"]], reasons)

    fresh = set(state["kept"])
    held = {row.traj_id for row in ledger.reserve()}
    committed = {row.traj_id for _, row in ledger.accepted()}
    for key in batch_keys(engine, state):
        decision = decisions[attempt_name(key)]
        traj_id, flags = decision["traj_id"], tuple(decision["flags"])
        if traj_id not in fresh:
            reasons = tuple(decision["reasons"])
            result.judgements.append(Judgement(key, decision["disposition"], reasons, flags))
            continue
        disposition, reasons = final[traj_id]
        result.judgements.append(Judgement(key, disposition, reasons, flags))
        envelope = ledger.attempt(key)
        assert envelope is not None
        result.candidates.append(
            Candidate(
                traj_id=traj_id,
                key=key,
                template=f"{envelope.task.domain}/{envelope.task.template}",
                instruction=envelope.task.instruction,
                behaviors=tuple(decision["behaviors"]),
                calls_hash=decision["calls_hash"],
                payload_sha256=ledger.payload_sha256(key),
            )
        )
    for traj_id, (disposition, reasons) in final.items():
        if traj_id in fresh or (traj_id in held and disposition == "deferred"):
            continue  # judged above, or still waiting for the same reason
        if traj_id in committed:
            result.removed.append(traj_id)
        result.judgements.append(Judgement(ledger.key_of(traj_id), disposition, reasons))

    start = ledger.next_position()
    for position, traj_id in enumerate(chosen["accepted"], start):
        if final[traj_id][0] == "accepted":
            result.accepted.append((position, traj_id))
    result.next_position = start + len(chosen["accepted"])
    counts = Counter(item.disposition for item in result.judgements)
    result.summary = {
        "teacher": engine.role,
        "accepted": len(result.accepted) - len(result.removed),
        "judged": dict(sorted(counts.items())),
        "deficits": chosen["deficits"],
    }
    return result


def nobody_answered(engine: Engine, state: State) -> bool:
    """A whole batch without a single reply means that the endpoint is gone, not that we were
    unlucky. Going on would only use up tasks."""
    found = [decision["disposition"] for decision in state["decisions"].values()]
    enough = len(found) >= engine.config.proposal_batch_size
    return enough and set(found) == {"infrastructure_failure"}


async def persist(engine: Engine, state: State) -> State:
    if not engine.ledger.committed(state["batch_id"]):
        result = assemble(engine, state)
        engine.hook("before_commit")
        engine.ledger.commit(result)
        engine.hook("ledger_committed")
    stop = "complete" if stop_reason(engine) == "complete" else None
    if nobody_answered(engine, state):
        stop = "endpoint_unavailable"
    return {"stats": engine.ledger.totals(), "stop": stop}
