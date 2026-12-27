"""Which checkpoint advances, decided on dev tasks only, and what the choice was worth.

The rule was fixed before any training: highest dev success@1, then highest no-call accuracy, then
the earlier step. `selection.json` holds everything the rule reads, so anyone can repeat it.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .metrics import IncompleteResultsError, no_call_accuracy, success_at_1
from .results import AttemptRow
from .stats import paired_bootstrap, require_comparable
from .suites import SuiteFile

RULE = ("dev success@1", "dev no-call accuracy", "earlier step")
IFEVAL_LIMIT = -2.0  # percentage points
SPLITS = ("test", "heldout")


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DevScore(_Record):
    """One checkpoint on the dev tasks. Holds counts, so no rounding can decide a tie."""

    run_id: str
    step: int = Field(ge=1)
    checkpoint_revision: str
    suite_id: str
    split: Literal["dev"] = "dev"
    passed: int = Field(ge=0)
    tasks: int = Field(ge=1)
    no_call_passed: int = Field(ge=0)
    no_call_tasks: int = Field(ge=1)

    @model_validator(mode="after")
    def _counts_fit(self) -> "DevScore":
        if self.passed > self.tasks or self.no_call_passed > self.no_call_tasks:
            raise ValueError("more passes than tasks")
        return self


def dev_score(
    rows: Sequence[AttemptRow],
    suite: SuiteFile,
    *,
    run_id: str,
    step: int,
    revision: str,
    root: Path | None = None,
) -> DevScore:
    """Refuses anything but one greedy attempt at every dev task."""
    foreign = sorted({row.suite for row in rows} - {"dev"})
    if foreign:
        raise ValueError(f"selection may only see dev results, found {foreign}")
    outcomes = success_at_1(rows)
    if len(outcomes) != suite.suites["dev"].count or len(rows) != len(outcomes):
        raise IncompleteResultsError(
            f"{run_id} step {step}: {len(outcomes)} of {suite.suites['dev'].count} dev tasks"
        )
    if {row.suite_id for row in rows} != {suite.suite_id}:
        raise IncompleteResultsError(f"{run_id} step {step} was scored on another suite")
    expected = {task.task_id for task in suite.tasks(root or Path.cwd(), "dev")}
    found = {row.task_id for row in rows}
    if found != expected:
        raise IncompleteResultsError(f"{run_id} step {step} was not scored on the frozen dev tasks")
    answers = no_call_accuracy(rows)["overall"]
    return DevScore(
        run_id=run_id,
        step=step,
        checkpoint_revision=revision,
        suite_id=suite.suite_id,
        passed=sum(value == 1.0 for value in outcomes.values()),
        tasks=len(outcomes),
        no_call_passed=answers.count,
        no_call_tasks=answers.total,
    )


def choose(scores: Sequence[DevScore]) -> tuple[DevScore, str]:
    """The winner, and which part of the rule decided."""
    if not scores:
        raise IncompleteResultsError("there is no scored checkpoint to choose from")
    if len({(s.suite_id, s.tasks, s.no_call_tasks) for s in scores}) != 1:
        raise IncompleteResultsError("the checkpoints were not scored on the same dev tasks")
    if len({s.step for s in scores}) != len(scores):
        raise IncompleteResultsError("a step was scored twice")
    best = max(scores, key=lambda s: (s.passed, s.no_call_passed, -s.step))
    level = [s for s in scores if s.passed == best.passed]
    if len(level) == 1:
        return best, RULE[0]
    level = [s for s in level if s.no_call_passed == best.no_call_passed]
    return best, RULE[1] if len(level) == 1 else RULE[2]


class Parentage(_Record):
    """What a later plan must load to continue from the chosen checkpoint."""

    base: str
    base_revision: str
    storage: Literal["bf16", "nf4"]
    template_sha256: str
    vocabulary_sha256: str
    adapter_rank: int
    adapter_alpha: int
    order_sha256: str
    mixture: str
    training_identity_sha256: str


class Selection(_Record):
    """One model's record in selection.json."""

    model: str
    run_id: str
    parent: Parentage
    eligible: list[DevScore] = Field(min_length=1)
    chosen_step: int
    chosen_revision: str
    decided_by: str
    final_step: int
    comparison_runs: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _follows_from_the_scores(self) -> "Selection":
        """A file whose choice does not follow from its own numbers cannot be loaded."""
        best, reason = choose(self.eligible)
        if (best.step, best.checkpoint_revision, reason) != (
            self.chosen_step,
            self.chosen_revision,
            self.decided_by,
        ):
            raise ValueError(f"the scores select step {best.step} by {reason}")
        if self.final_step != max(score.step for score in self.eligible):
            raise ValueError("final_step is not the last scored step")
        return self


def select(model: str, parent: Parentage, scores: Sequence[DevScore], runs: list[str]) -> Selection:
    best, reason = choose(scores)
    return Selection(
        model=model,
        run_id=best.run_id,
        parent=parent,
        eligible=sorted(scores, key=lambda s: s.step),
        chosen_step=best.step,
        chosen_revision=best.checkpoint_revision,
        decided_by=reason,
        final_step=max(score.step for score in scores),
        comparison_runs=runs,
    )


# What the chosen checkpoint achieved


def compare(
    candidate: Sequence[AttemptRow],
    base: Sequence[AttemptRow],
    ifeval: Mapping[str, float] | None,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Candidate minus base per split, the strict IFEval change, and every gate on its own.

    `ifeval` holds the two strict accuracies as shares, under "candidate" and "base".
    """
    require_comparable(candidate, base)
    splits: dict[str, Any] = {}
    for name in SPLITS:
        pair = [success_at_1([r for r in rows if r.suite == name]) for rows in (candidate, base)]
        if not pair[0]:
            raise IncompleteResultsError(f"there are no {name} results")
        found = paired_bootstrap(*pair, seed=seed)
        splits[name] = {
            "n": found.n,
            "difference_points": round(found.difference, 3),
            "low": round(found.low, 3),
            "high": round(found.high, 3),
            "seed": found.seed,
            "resamples": found.resamples,
            "conclusion": found.conclusion,
        }
    change = None if ifeval is None else (ifeval["candidate"] - ifeval["base"]) * 100
    gates = {f"{name}_gain": _status(row["conclusion"] == "gain") for name, row in splits.items()}
    # Rounded, so that a drop of exactly two points is not failed by floating point.
    kept = None if change is None else round(change, 6) >= IFEVAL_LIMIT
    gates["ifeval_kept"] = _status(kept)
    values = set(gates.values())
    overall = "missed" if "missed" in values else "unmeasured" if "unmeasured" in values else "met"
    return {
        "splits": splits,
        "ifeval_strict_change_points": None if change is None else round(change, 3),
        "gates": gates,
        "overall": overall,
    }


def _status(passed: bool | None) -> str:
    return "unmeasured" if passed is None else "met" if passed else "missed"


def comparison_table(results: Mapping[str, Mapping[str, Any]]) -> str:
    lines = [
        "Percentage points, candidate minus base, with paired 95% intervals. A gate is met only",
        "when the whole interval is above zero.",
        "",
        "| Model | Split | n | Difference | 95% interval | Conclusion | Gate |",
        "| --- | --- | ---: | ---: | --- | --- | --- |",
    ]
    for model, result in results.items():
        for name, row in result["splits"].items():
            interval = f"{row['low']:+.1f} to {row['high']:+.1f}"
            cells = [model, name, str(row["n"]), f"{row['difference_points']:+.1f}", interval]
            cells += [row["conclusion"], result["gates"][f"{name}_gain"]]
            lines.append(f"| {' | '.join(cells)} |")
        change = result["ifeval_strict_change_points"]
        shown = "n/a" if change is None else f"{change:+.1f}"
        gate = result["gates"]["ifeval_kept"]
        lines.append(f"| {model} | IFEval strict | | {shown} | at least -2.0 | | {gate} |")
    return "\n".join(lines) + "\n"
