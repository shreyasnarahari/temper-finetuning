"""Count observed behavior and decide which verified rows get a slot."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from temper_sandbox.core.hashing import canonical_json
from temper_sandbox.core.records import Task
from temper_sandbox.core.state import Event

from .config import Behavior, Quotas


def observed(task: Task, events: list[Event]) -> tuple[Behavior, ...]:
    """What a verified episode really did, whatever its template was meant to teach."""
    if not events:
        return ("no_call",) if task.call_policy == "no_call" else ("clarify",)
    found: list[Behavior] = []
    if max(Counter(event.turn for event in events).values()) > 1:
        found.append("parallel")
    if len({canonical_json([event.tool, event.arguments]) for event in events}) >= 3:
        found.append("three_calls")
    recovered = any(
        failed.outcome != "ok" and later.outcome == "ok" and later.tool == failed.tool
        for failed in events
        for later in events
        if later.turn > failed.turn
    )
    if recovered:
        found.append("error_recovery")
    return tuple(found)


@dataclass(frozen=True)
class Row:
    """The part of a verified trajectory that quotas look at."""

    traj_id: str
    template: str  # qualified by its domain
    behaviors: tuple[Behavior, ...]


@dataclass
class Selection:
    accepted: list[Row] = field(default_factory=list)
    displaced: list[Row] = field(default_factory=list)
    deferred: dict[str, str] = field(default_factory=dict)  # trajectory ID -> reason


class Population:
    """Accepted rows in order, with their quota counts."""

    def __init__(self, rows: Iterable[Row], target: int, quotas: Quotas | None) -> None:
        self.rows = list(rows)
        self.target = target
        self.quotas = quotas
        self.minima = quotas.minima(target) if quotas else {}
        self.cap = quotas.template_cap(target) if quotas else target
        self.behaviors: Counter[str] = Counter(b for row in self.rows for b in row.behaviors)
        self.templates: Counter[str] = Counter(row.template for row in self.rows)

    def deficits(self) -> dict[str, int]:
        missing = {name: low - self.behaviors[name] for name, low in self.minima.items()}
        return {name: count for name, count in missing.items() if count > 0}

    @property
    def open_slots(self) -> int:
        return self.target - len(self.rows)

    @property
    def complete(self) -> bool:
        return self.open_slots <= 0 and not self.deficits()

    def add(self, row: Row) -> None:
        self.rows.append(row)
        self.behaviors.update(row.behaviors)
        self.templates[row.template] += 1

    def remove(self, row: Row) -> None:
        self.rows.remove(row)
        self.behaviors.subtract(row.behaviors)
        self.templates[row.template] -= 1

    def refusal(self, row: Row) -> str | None:
        """Why a row cannot take an open slot, or None if it can.

        Enough slots stay reserved for every missing behavior, even if no future row covers two of
        them. The quotas can therefore always be met by filling the remaining slots.
        """
        if self.templates[row.template] >= self.cap:
            return "template_full"
        if self.open_slots <= 0:
            return "population_full"
        missing = self.deficits()
        after = sum(count - (name in row.behaviors) for name, count in missing.items())
        return "reserved_for_deficits" if after > self.open_slots - 1 else None

    def replaceable(self, newcomer: Row) -> Row | None:
        """A surplus row whose removal opens no deficit, from the fullest template, newest first."""
        gained = Counter(newcomer.behaviors)
        best = None
        for order, row in enumerate(self.rows):
            left = (
                self.behaviors[b] + gained[b] - 1 >= self.minima.get(b, 0) for b in row.behaviors
            )
            if all(left):
                rank = (self.templates[row.template], order)
                best = max(best, (rank, row), key=lambda item: item[0]) if best else (rank, row)
        return best[1] if best else None


def select(population: Population, candidates: Iterable[Row]) -> Selection:
    """Give slots to candidates in order. Changes the population to match."""
    result = Selection()
    for row in candidates:
        reason = population.refusal(row)
        if reason == "population_full" and set(row.behaviors) & population.deficits().keys():
            surplus = population.replaceable(row)
            if surplus is not None:
                population.remove(surplus)
                if surplus in result.accepted:
                    result.accepted.remove(surplus)
                    result.deferred[surplus.traj_id] = "displaced"
                else:
                    result.displaced.append(surplus)
                reason = None
        if reason is None:
            population.add(row)
            result.accepted.append(row)
        else:
            result.deferred[row.traj_id] = reason
    return result
