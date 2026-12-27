"""Which prompts are practised next: those that the current policy sometimes solves.

A group in which every completion passes, or none does, has equal rewards and teaches nothing.
Before each epoch some prompts are tried a few times, and only the mixed ones are kept. The result
is part of the checkpoint, so a resumed run practises the same prompts.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from temper_sandbox.core.hashing import stable_hash

from ..config import Curriculum


class NothingToPractiseError(RuntimeError):
    """No prompt is mixed. The parent or the prompts have to change, never the split."""


@dataclass(frozen=True)
class Epoch:
    """One screening and the updates that use it."""

    number: int
    first_update: int  # counted from 0
    policy_step: int  # updates behind the policy that was screened
    successes: dict[str, int]  # every screened prompt, admitted or not
    admitted: list[str]
    order: list[str]  # one entry per group, in the order of use
    groups: int  # per update

    @property
    def updates(self) -> int:
        return len(self.order) // self.groups

    @property
    def end(self) -> int:
        return self.first_update + self.updates

    def prompts(self, update: int) -> list[str]:
        start = (update - self.first_update) * self.groups
        return self.order[start : start + self.groups]


def admits(successes: int, rules: Curriculum) -> bool:
    return rules.lowest <= successes <= rules.highest


def distribution(successes: Mapping[str, int], attempts: int) -> dict[str, int]:
    found = Counter(successes.values())
    return {str(wins): found[wins] for wins in range(attempts + 1)}


@dataclass
class Plan:
    """All epochs so far. Prompts that were not screened lately come first."""

    rules: Curriculum
    ids: Sequence[str]
    seed: int
    groups: int
    epochs: list[Epoch] = field(default_factory=list)

    def covers(self, update: int) -> bool:
        return bool(self.epochs) and update < self.epochs[-1].end

    def candidates(self) -> list[str]:
        """The next prompts to screen: a fixed walk through seeded permutations of all prompts."""
        size = min(self.rules.screen, len(self.ids))
        start = len(self.epochs) * size
        chosen: list[str] = []
        lap = start // len(self.ids)
        while len(chosen) < size:
            order = sorted(self.ids, key=lambda name: stable_hash([self.seed, "screen", lap, name]))
            offset = max(0, start - lap * len(self.ids))
            fresh = [name for name in order[offset:] if name not in chosen]
            chosen += fresh[: size - len(chosen)]
            lap += 1
        return chosen

    def admit(self, update: int, successes: Mapping[str, int]) -> Epoch:
        """Open the epoch that starts with this update."""
        rules = self.rules
        if any(not 0 <= wins <= rules.attempts for wins in successes.values()):
            raise ValueError("a prompt has more successes than attempts")
        admitted = [name for name, wins in successes.items() if admits(wins, rules)]
        number = len(self.epochs)
        # Each pass fills whole updates. The remainder would leave an update with fewer groups, or
        # put one prompt into the same update twice where two passes meet.
        whole = len(admitted) // self.groups * self.groups
        order: list[str] = []
        for lap in range(rules.passes):
            order += sorted(
                admitted, key=lambda name: stable_hash([self.seed, "epoch", number, lap, name])
            )[:whole]
        if not order:
            raise NothingToPractiseError(
                f"{len(admitted)} of {len(successes)} prompts are mixed, {self.groups} are needed. "
                f"Successes out of {rules.attempts}: {distribution(successes, rules.attempts)}"
            )
        epoch = Epoch(number, update, update, dict(successes), admitted, order, self.groups)
        self.epochs.append(epoch)
        return epoch

    def dump(self) -> dict[str, Any]:
        return {"epochs": [vars(epoch) for epoch in self.epochs]}

    def restore(self, document: Mapping[str, Any]) -> None:
        self.epochs = [Epoch(**row) for row in document["epochs"]]
        known = set(self.ids)
        if any(name not in known for epoch in self.epochs for name in epoch.successes):
            raise ValueError("the saved curriculum names prompts that this run does not have")
