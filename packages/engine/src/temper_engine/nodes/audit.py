"""Stop every so many accepted rows and let a person judge a fixed random sample."""

from typing import Any, Literal

from langgraph.types import interrupt
from pydantic import Field, ValidationError, model_validator
from temper_sandbox.core.records import Record
from temper_sandbox.core.rng import make_rng

from ..engine import Engine, State
from ..store import Audit

Aspect = Literal[
    "task_interpretation", "end_state", "side_effects", "grounded_answer", "policy_compliance"
]
ASPECTS: tuple[Aspect, ...] = (
    "task_interpretation",
    "end_state",
    "side_effects",
    "grounded_answer",
    "policy_compliance",
)
Defect = Literal[
    "ambiguous_task",
    "wrong_interpretation",
    "wrong_end_state",
    "unwanted_side_effect",
    "ungrounded_answer",
    "policy_violation",
    "unclear_answer",
    "wrong_tool_linkage",
    "verifier_bug",
]


class RowReview(Record):
    """One reviewer's judgement of one row."""

    traj_id: str
    decision: Literal["accept", "reject", "investigate"]
    checks: dict[Aspect, Literal["pass", "fail", "not_applicable"]]
    defects: list[Defect] = Field(default_factory=list)
    note: str = ""

    @model_validator(mode="after")
    def _decision_follows_from_the_checks(self) -> "RowReview":
        if set(self.checks) != set(ASPECTS):
            raise ValueError(f"judge every aspect: {', '.join(ASPECTS)}")
        failed = "fail" in self.checks.values()
        if self.decision == "accept" and (failed or self.defects):
            raise ValueError("an accepted row passes every aspect and has no defect")
        if self.decision != "accept" and not self.defects:
            raise ValueError(f"name at least one defect to {self.decision} a row")
        return self


class AuditDecision(Record):
    audit_id: str
    reviewer: str = Field(min_length=1)
    rows: list[RowReview]


def problems(audit: Audit, decision: Any) -> list[str]:
    """Why a decision cannot be used, or an empty list."""
    try:
        parsed = AuditDecision.model_validate(decision)
    except ValidationError as error:
        return [
            f"{'.'.join(map(str, item['loc'])) or 'decision'}: {item['msg']}"
            for item in error.errors(include_url=False, include_input=False)
        ]
    if parsed.audit_id != audit.audit_id:
        return [f"the decision is for {parsed.audit_id}, waiting for {audit.audit_id}"]
    named = [row.traj_id for row in parsed.rows]
    found = [f"{item} is not in the sample" for item in named if item not in audit.sample]
    found += [f"{item} has no decision" for item in audit.sample if item not in named]
    if len(set(named)) != len(named):
        found.append("a row is judged twice")
    return found


def due(engine: Engine, state: State) -> Audit | None:
    """The next unfinished block that is full, with its sample."""
    config, ledger = engine.config, engine.ledger
    if not state["batch_id"] or ledger.committed(state["batch_id"]):
        return None
    block = ledger.finished_audits() + len(state["audits"]) + 1
    first, last = (block - 1) * config.audit_every + 1, block * config.audit_every
    start = ledger.next_position()
    pending = dict(enumerate(state["selection"]["accepted"], start))
    if start + len(pending) - 1 < last:
        return None
    displaced = set(state["selection"]["displaced"])
    rows = {position: row.traj_id for position, row in ledger.accepted()} | pending
    inside = [
        traj_id
        for position, traj_id in sorted(rows.items())
        if first <= position <= last and traj_id not in displaced
    ]
    rng = make_rng(config.seed, "audit", ledger.digest, str(block))
    sample = rng.sample(inside, min(len(inside), config.audit_sample))
    return Audit(f"block-{block:04d}", block, first, last, tuple(sample))


async def audit(engine: Engine, state: State) -> State:
    """Judge at most one block. The graph comes back here while another one is due."""
    wanted = due(engine, state)
    if wanted is None:
        return {}
    wanted = engine.ledger.open_audit(wanted)  # the sample survives a crash before the answer
    engine.hook("audit_opened")
    errors: list[str] = []
    while True:
        answer = interrupt(
            {"audit_id": wanted.audit_id, "sample": list(wanted.sample), "errors": errors}
        )
        errors = problems(wanted, answer)
        if not errors:
            break
    decision = AuditDecision.model_validate(answer).model_dump(mode="json")
    return {"audits": [*state["audits"], {"audit_id": wanted.audit_id, "decision": decision}]}
