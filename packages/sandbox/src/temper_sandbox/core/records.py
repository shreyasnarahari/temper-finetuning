"""Canonical records shared by the engine, training and evaluation.

M0 defines only what the fake flow needs. Task, Verdict and Trajectory arrive with M1.
"""

from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolSpec(Record):
    name: str
    description: str
    parameters: dict[str, Any]
    domain: str
    mutates: bool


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


class Policy(Protocol):
    async def act(self, messages: list[Message], tools: list[ToolSpec]) -> Message: ...
