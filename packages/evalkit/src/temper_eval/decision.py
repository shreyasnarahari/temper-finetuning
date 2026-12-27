"""What DPO and GRPO achieved over their own SFT parent, and when GRPO should stop.

The gates were fixed before any training. DPO has to raise heldout pass^3 with the whole paired
interval above zero, without lowering test success@1. GRPO has to raise heldout success@1. A missed
gate is written down with the same numbers as a met one.
"""

from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .metrics import IncompleteResultsError, pass_at_3, success_at_1
from .results import AttemptRow
from .runner import Checkpoint, ModelRun
from .selection import DevScore, choose
from .stats import paired_bootstrap, require_comparable

Stage = Literal["dpo", "grpo"]
METRICS = {"success_at_1": success_at_1, "pass_at_3": pass_at_3}
# (metric, split, what the paired difference must do)
GATES: dict[
    Stage, tuple[tuple[str, str, Literal["interval_above_zero", "not_below_zero"]], ...]
] = {
    "dpo": (
        ("pass_at_3", "heldout", "interval_above_zero"),
        ("success_at_1", "test", "not_below_zero"),
    ),
    "grpo": (("success_at_1", "heldout", "interval_above_zero"),),
}
# Both runs start at the SFT weights and train that same adapter further.
COMPOSITION = (
    "One adapter on the base model. It already contains the SFT update, so the SFT adapter must "
    "not be applied as well."
)


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Difference(_Record):
    metric: str
    split: str
    tasks: int
    candidate_passed: int
    parent_passed: int
    difference_points: float
    low: float
    high: float
    seed: int
    resamples: int
    conclusion: str
    gate: str | None = None
    met: bool | None = None


class Decision(_Record):
    """One stage's record under docs/results. Counts, not only shares."""

    stage: Stage
    status: Literal["met", "missed"]
    parent_run: str
    candidate_run: str
    selected_step: int = Field(ge=1)
    dev_scores: list[DevScore] = Field(min_length=1)
    decided_by: str
    suite_id: str
    differences: list[Difference]
    stopped_because: str = Field(min_length=3)
    costs: dict[str, float]
    adapters: str = COMPOSITION

    @model_validator(mode="after")
    def _follows_from_its_numbers(self) -> "Decision":
        best, reason = choose(self.dev_scores)
        if best.suite_id != self.suite_id:
            raise ValueError("dev scores belong to another suite")
        if (best.step, reason) != (self.selected_step, self.decided_by):
            raise ValueError(f"the dev scores select step {best.step} by {reason}")
        gated = [d for d in self.differences if d.gate]
        if [(d.metric, d.split, d.gate) for d in gated] != list(GATES[self.stage]):
            raise ValueError(f"the gates of {self.stage} are {GATES[self.stage]}")
        if any(d.met != _met(d.gate, d.low, d.difference_points) for d in gated):
            raise ValueError("a gate does not follow from its interval")
        if (self.status == "met") != all(d.met for d in gated):
            raise ValueError("the status does not follow from the gates")
        return self


def _met(gate: str | None, low: float, difference: float) -> bool:
    return low > 0 if gate == "interval_above_zero" else difference >= 0


def differences(
    stage: Stage, candidate: Sequence[AttemptRow], parent: Sequence[AttemptRow], seed: int
) -> list[Difference]:
    """Every metric on both reported splits. The gated ones come first."""
    require_comparable(candidate, parent)
    gates = {(metric, split): gate for metric, split, gate in GATES[stage]}
    every = [(m, s) for m in METRICS for s in ("test", "heldout")]
    found = []
    for metric, split in [*gates, *(key for key in every if key not in gates)]:
        pair = [
            METRICS[metric]([row for row in rows if row.suite == split])
            for rows in (candidate, parent)
        ]
        if not pair[0]:
            raise IncompleteResultsError(f"there are no {split} results for {metric}")
        result = paired_bootstrap(*pair, seed=seed)
        gate = gates.get((metric, split))
        low, points = round(result.low, 3), round(result.difference, 3)
        found.append(
            Difference(
                metric=metric,
                split=split,
                tasks=result.n,
                candidate_passed=int(sum(pair[0].values())),
                parent_passed=int(sum(pair[1].values())),
                difference_points=points,
                low=low,
                high=round(result.high, 3),
                seed=result.seed,
                resamples=result.resamples,
                conclusion=result.conclusion,
                gate=gate,
                met=None if gate is None else _met(gate, low, points),
            )
        )
    return found


def stage_checkpoint(stage: str, candidate: ModelRun, parent: ModelRun) -> Checkpoint:
    """Only compare a continuation to the exact SFT checkpoint it continued."""
    if (
        parent.stage != "sft"
        or len(parent.checkpoints) != 1
        or candidate.origin != parent.origin
        or len(candidate.checkpoints) != 2
        or candidate.checkpoints[:-1] != parent.checkpoints
        or candidate.checkpoints[-1].stage != stage
    ):
        raise IncompleteResultsError(
            f"{candidate.run_id} has no verified {stage} lineage from {parent.run_id}"
        )
    return candidate.checkpoints[-1]


def decide(
    stage: Stage,
    *,
    parent_run: str,
    candidate_run: str,
    dev_scores: Sequence[DevScore],
    candidate: Sequence[AttemptRow],
    parent: Sequence[AttemptRow],
    stopped_because: str,
    costs: Mapping[str, float],
    seed: int = 20261226,
    candidate_revision: str | None = None,
    candidate_model_id: str | None = None,
    checkpoint_run: str | None = None,
    checkpoint_step: int | None = None,
) -> Decision:
    best, reason = choose(dev_scores)
    if any(row.suite_id != best.suite_id for row in (*candidate, *parent)):
        raise IncompleteResultsError("dev scores belong to another evaluation suite")
    if len({s.run_id for s in dev_scores}) != 1 or best.run_id not in (
        candidate_run,
        checkpoint_run,
    ):
        raise IncompleteResultsError(
            f"the dev scores select {best.run_id}, not the candidate {candidate_run}"
        )
    if candidate_revision is not None and best.checkpoint_revision != candidate_revision:
        raise IncompleteResultsError(
            f"the selected checkpoint is {best.checkpoint_revision}, "
            f"the scored revision is {candidate_revision}"
        )
    if checkpoint_step is not None and best.step != checkpoint_step:
        raise IncompleteResultsError("scored checkpoint step differs from the dev selection")
    if candidate_revision is not None and any(
        row.model_id != candidate_model_id for row in candidate
    ):
        raise IncompleteResultsError("the candidate rows are not from the selected checkpoint")
    found = differences(stage, candidate, parent, seed)
    return Decision(
        stage=stage,
        status="met" if all(d.met for d in found if d.gate) else "missed",
        parent_run=parent_run,
        candidate_run=candidate_run,
        selected_step=best.step,
        dev_scores=sorted(dev_scores, key=lambda score: score.step),
        decided_by=reason,
        suite_id=candidate[0].suite_id,
        differences=found,
        stopped_because=stopped_because,
        costs=dict(costs),
    )


class StopRule(_Record):
    stop: bool
    parent_passed: int
    passed: dict[int, int]
    reason: str


def stop_early(parent: DevScore, scores: Sequence[DevScore]) -> StopRule:
    """After the midpoint and step 600: go on only if one of them beats the SFT parent on dev.

    The source plan looked at heldout here. That would let heldout choose the checkpoint, so the
    fixed dev tasks decide and heldout stays sealed.
    """
    if len(scores) < 2:
        raise IncompleteResultsError("the rule needs the midpoint and the step-600 score")
    if len({(s.suite_id, s.tasks) for s in (parent, *scores)}) != 1:
        raise IncompleteResultsError("the scores come from different dev tasks")
    passed = {score.step: score.passed for score in sorted(scores, key=lambda s: s.step)}
    stop = max(passed.values()) <= parent.passed
    reason = "neither score beats the parent" if stop else "at least one score beats the parent"
    return StopRule(stop=stop, parent_passed=parent.passed, passed=passed, reason=reason)
