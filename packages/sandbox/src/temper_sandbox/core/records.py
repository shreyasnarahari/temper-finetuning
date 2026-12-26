"""Canonical records shared by the sandbox, engine, training and evaluation."""

from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = 1

# "pilot" extends the source design. It holds the seeds used to probe difficulty before the
# evaluation lists are frozen, and is never trained on or reported.
Split = Literal["train", "dev", "test", "heldout", "pilot"]
CallPolicy = Literal["must_call", "no_call", "clarify"]
Source = Literal["teacher", "policy", "when2call", "xlam", "toucan", "watchtower"]
Termination = Literal["final_answer", "step_cap", "malformed_reply", "forged_message"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolSpec(Record):
    name: str = Field(pattern=r"^[a-z_]+\.[a-z_]+$")
    description: str = Field(min_length=1)
    parameters: dict[str, Any]
    domain: str
    mutates: bool

    @model_validator(mode="after")
    def _name_is_domain_qualified(self) -> "ToolSpec":
        if not self.name.startswith(f"{self.domain}."):
            raise ValueError(f"{self.name} is not qualified by its domain {self.domain}")
        return self


class ToolCall(Record):
    id: str
    name: str
    arguments: dict[str, Any]


class Message(Record):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    thinking: str | None = None

    @model_validator(mode="after")
    def _fields_match_the_role(self) -> "Message":
        if self.role == "tool":
            if self.tool_call_id is None or self.content is None:
                raise ValueError("a tool message needs tool_call_id and content")
        elif self.tool_call_id is not None:
            raise ValueError(f"a {self.role} message cannot carry a tool result")
        if self.role != "assistant" and (self.tool_calls or self.thinking is not None):
            raise ValueError(f"a {self.role} message cannot carry calls or thinking")
        if self.role in ("system", "user") and self.content is None:
            raise ValueError(f"a {self.role} message needs content")
        return self


class TranscriptError(ValueError):
    """Messages that no episode could have produced."""


def validate_transcript(messages: list[Message]) -> None:
    """Every call gets exactly one reply, in order, before the next assistant turn."""
    seen: set[str] = set()
    pending: list[str] = []
    for message in messages:
        if message.role == "tool":
            if message.tool_call_id in seen and message.tool_call_id not in pending:
                raise TranscriptError(f"duplicate reply to {message.tool_call_id}")
            if message.tool_call_id not in pending:
                raise TranscriptError(f"orphan tool result {message.tool_call_id}")
            if message.tool_call_id != pending[0]:
                raise TranscriptError(f"{message.tool_call_id} is answered out of order")
            pending.pop(0)
            continue
        if pending:
            raise TranscriptError(f"calls {pending} have no reply")
        for call in message.tool_calls:
            if call.id in seen:
                raise TranscriptError(f"call ID {call.id} is used twice")
            seen.add(call.id)
            pending.append(call.id)
    if pending:
        raise TranscriptError(f"calls {pending} have no reply")


class Task(Record):
    task_id: str
    domain: str
    template: str
    split: Split
    instruction: str = Field(min_length=1)
    seed: int = Field(ge=0)
    call_policy: CallPolicy
    tool_names: list[str]
    optimal_steps: int = Field(ge=1)
    max_steps: int = Field(default=12, ge=1)
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _identity_and_budget(self) -> "Task":
        expected = f"{self.domain}/{self.template}/{self.seed}"
        if self.task_id != expected:
            raise ValueError(f"task_id is {self.task_id}, expected {expected}")
        if self.optimal_steps > self.max_steps:
            raise ValueError("the golden solution does not fit in max_steps")
        if len(set(self.tool_names)) != len(self.tool_names) or not self.tool_names:
            raise ValueError("tool_names must be nonempty and unique")
        return self


class Verdict(Record):
    success: bool
    checks: dict[str, bool]
    violations: list[str] = Field(default_factory=list)
    steps: int = Field(ge=0)
    invalid_calls: int = Field(ge=0)

    @model_validator(mode="after")
    def _success_needs_every_check(self) -> "Verdict":
        if self.success and (not self.checks or not all(self.checks.values())):
            raise ValueError("success is impossible with a failed or missing check")
        return self


class Trajectory(Record):
    traj_id: str
    task: Task
    messages: list[Message]
    verdict: Verdict
    model_id: str
    source: Source
    license: str
    sandbox_hash: str
    engine_version: str
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)


class PreferencePair(Record):
    pair_id: str
    task_id: str
    prompt: list[Message]
    chosen: list[Message] = Field(min_length=1)
    rejected: list[Message] = Field(min_length=1)
    reason: Literal["success_vs_fail", "fewer_steps", "no_call", "valid_args", "operator"]
    source: str

    @model_validator(mode="after")
    def _continuations_differ(self) -> "PreferencePair":
        if self.chosen == self.rejected:
            raise ValueError("chosen and rejected are identical")
        return self


class Policy(Protocol):
    async def act(self, messages: list[Message], tools: list[ToolSpec]) -> Message: ...
