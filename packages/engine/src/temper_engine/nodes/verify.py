"""Rebuild every backend from its seed and trust only what the replay produces."""

from collections.abc import Iterator

from temper_sandbox.core.episode import replay, trajectory_id
from temper_sandbox.core.identity import sandbox_hash
from temper_sandbox.core.records import Task, TranscriptError
from temper_sandbox.core.splits import SplitError, require_trainable
from temper_sandbox.core.storage import AttemptEnvelope
from temper_sandbox.domains import load_domain

from ..engine import Engine, State, attempt_name
from ..provenance import prohibited
from ..quotas import observed
from ..similarity import calls_hash
from ..store import Key


class LostAttemptError(RuntimeError):
    """A proposed attempt left neither an answer nor a failure behind."""


def batch_keys(engine: Engine, state: State) -> Iterator[Key]:
    """Every key of the batch in proposal order. This order also decides who wins a tie."""
    for work in state["tasks"]:
        for index in work["samples"]:
            yield engine.key(work["task"]["task_id"], index)


def judge(
    envelope: AttemptEnvelope,
    expected: Task,
    *,
    namespace: str = "",
    sample_index: int | None = None,
    model_id: str | None = None,
) -> dict:
    """The verdict on one stored attempt, computed from scratch."""
    trajectory = envelope.trajectory
    assert trajectory is not None
    found = {"traj_id": trajectory.traj_id, "disposition": None, "reasons": [], "flags": []}
    try:
        require_trainable(envelope.task)
    except SplitError as error:
        return {**found, "disposition": "quarantined", "reasons": [f"split: {error}"]}
    if envelope.task != expected or trajectory.task != expected:
        return {**found, "disposition": "quarantined", "reasons": ["task_differs_from_proposal"]}
    if trajectory.sandbox_hash != sandbox_hash():
        return {**found, "disposition": "quarantined", "reasons": ["sandbox_hash_mismatch"]}
    if envelope.model_id != trajectory.model_id or (
        model_id is not None and envelope.model_id != model_id
    ):
        return {**found, "disposition": "quarantined", "reasons": ["model_id_mismatch"]}
    if sample_index is not None and envelope.sample_index != sample_index:
        return {**found, "disposition": "quarantined", "reasons": ["sample_index_mismatch"]}
    if trajectory.source != "teacher" or not trajectory.license:
        return {**found, "disposition": "quarantined", "reasons": ["provenance"]}
    if prohibited([trajectory.model_id, envelope.model_id]):
        return {**found, "disposition": "quarantined", "reasons": ["prohibited_generator"]}
    expected_id = trajectory_id(
        expected.task_id, trajectory.model_id, envelope.sample_index, namespace
    )
    if trajectory.traj_id != expected_id:
        return {**found, "disposition": "quarantined", "reasons": ["traj_id_mismatch"]}
    try:
        result = replay(envelope, load_domain(expected.domain))
    except TranscriptError as error:
        return {**found, "disposition": "quarantined", "reasons": [f"transcript: {error}"]}
    if not result.matches:
        labels = sorted({line.split(":")[0] for line in result.differences})
        reasons = [f"replay_differs:{label}" for label in labels]
        return {**found, "disposition": "quarantined", "reasons": reasons}
    verdict = trajectory.verdict
    found["behaviors"] = list(observed(expected, result.backend.events))
    found["calls_hash"] = calls_hash(trajectory.messages)
    if not verdict.success:
        failed = sorted(name for name, passed in verdict.checks.items() if not passed)
        found |= {"disposition": "verifier_failed", "reasons": failed}
        found["flags"] = [*verdict.violations, *envelope.parse_errors]
    return found


async def verify(engine: Engine, state: State) -> State:
    if engine.ledger.committed(state["batch_id"]):
        return {}
    tasks = {w["task"]["task_id"]: Task.model_validate(w["task"]) for w in state["tasks"]}
    decisions = {}
    for key in batch_keys(engine, state):
        envelope = engine.ledger.attempt(key)
        if envelope is not None:
            decisions[attempt_name(key)] = judge(
                envelope,
                tasks[key.task_id],
                namespace=engine.config.namespace,
                sample_index=key.sample_index,
                model_id=key.model_id,
            )
            continue
        failures = engine.ledger.failures(key)
        if not failures:
            raise LostAttemptError(f"{attempt_name(key)} has no recorded outcome")
        kind, _ = failures[-1]
        overflow = kind == "context_overflow"
        decisions[attempt_name(key)] = {
            "traj_id": None,
            "disposition": "context_overflow" if overflow else "infrastructure_failure",
            "reasons": [kind],
            "flags": [],
        }
    return {"decisions": decisions}
