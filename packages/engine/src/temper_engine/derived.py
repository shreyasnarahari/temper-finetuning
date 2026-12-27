"""Rows that M5 and M6 derive from a frozen dataset version and from samples of a trained model."""

from typing import Any, Literal

from pydantic import Field, model_validator
from temper_sandbox.core.records import Message, PreferencePair, Record, Source, Task

DecisionKind = Literal["call", "recovery", "final", "direct", "clarify"]


class DeclaredTool(Record):
    """What a prompt shows of a tool, from the sandbox or from an import."""

    name: str
    description: str
    parameters: dict[str, Any]


class PairRow(Record):
    """One preference with everything needed to check it again."""

    schema_version: Literal[1] = 1
    pair: PreferencePair
    license: str
    parent_ids: list[str] = Field(min_length=1)  # the trajectories or the imported row
    tools: list[DeclaredTool]
    rule: str  # the deterministic predicate that chose the direction
    mode: str  # how the rejected branch failed
    decision_index: int = Field(ge=0)  # assistant turns that both branches share
    malformed: bool = False  # the rejected branch ends in text that is not a message
    lineage: dict[str, Any]  # checkpoint, schedule, sampling and verifier, or the import's source
    tokens: dict[str, int]  # prompt, chosen_scored, rejected_scored, longest_branch


class PromptRow(Record):
    """A verified trajectory cut before one assistant turn.

    `prefix` is all the model sees. `reference` is private and never rendered.
    """

    schema_version: Literal[1] = 1
    prompt_id: str
    traj_id: str
    source: Source
    license: str
    task: Task
    kind: DecisionKind
    decision_index: int = Field(ge=0)  # assistant turns before this one
    prefix: list[Message] = Field(min_length=2)
    state_sha256: str  # of the backend right before the turn
    sandbox_hash: str
    tokens: int = Field(ge=1)
    reference: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _ends_where_the_model_speaks(self) -> "PromptRow":
        if self.prefix[-1].role not in ("user", "tool"):
            raise ValueError("a prompt ends with a user message or a tool result")
        if sum(message.role == "assistant" for message in self.prefix) != self.decision_index:
            raise ValueError("decision_index does not count the turns of the prefix")
        return self
