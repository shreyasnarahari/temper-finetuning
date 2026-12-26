"""What every graph node works with. The graph state itself holds only plain data."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from temper_sandbox.core.records import Policy, Task

from .config import Campaign, Teacher
from .llm import ChatEndpoint, ChatPolicy, Decoding, Observer
from .overlap import EvaluationIndex
from .quotas import Population
from .similarity import DuplicateIndex
from .store import Key, Ledger


class Sampler(Protocol):
    """Makes one fresh policy for each logical attempt."""

    def policy(
        self, task: Task, sample_index: int, temperature: float, seed: int, observe: Observer
    ) -> Policy: ...


@dataclass(frozen=True)
class TeacherSampler:
    endpoint: ChatEndpoint
    teacher: Teacher
    config: Campaign

    def policy(
        self, task: Task, sample_index: int, temperature: float, seed: int, observe: Observer
    ) -> Policy:
        decoding = Decoding(
            temperature, self.config.top_p, self.config.top_k, self.config.max_tokens_per_turn
        )
        return ChatPolicy(self.endpoint, self.teacher.family, decoding, seed, observe)


def attempt_name(key: Key) -> str:
    """How graph state refers to an attempt."""
    return f"{key.task_id}#{key.sample_index}"


@dataclass
class Engine:
    config: Campaign
    ledger: Ledger
    evaluation: EvaluationIndex
    sampler: Sampler
    role: str = "primary"  # which teacher the endpoint is serving
    hook: Callable[[str], None] = lambda name: None  # crash tests stop the process here
    _duplicates: DuplicateIndex | None = field(default=None, repr=False)

    @property
    def teacher(self) -> Teacher:
        return self.config.teachers()[self.role]

    def key(self, task_id: str, sample_index: int) -> Key:
        return Key(task_id, self.teacher.model_id, sample_index)

    def population(self) -> Population:
        return Population(self.ledger.population(), self.config.target_verified, self.config.quotas)

    def duplicates(self) -> DuplicateIndex:
        """Every row that ever passed the gates, in commit order. Rebuilt after a restart.

        Rows that an audit rejected stay in it, because a copy would be wrong for the same reason.
        """
        rows = self.ledger.candidates()
        if self._duplicates is None or len(self._duplicates) > len(rows):
            self._duplicates = DuplicateIndex(self.config.seed)
        for row in rows[len(self._duplicates) :]:
            self._duplicates.add(row.traj_id, row.instruction, row.calls_hash)
        return self._duplicates


State = dict[str, Any]
