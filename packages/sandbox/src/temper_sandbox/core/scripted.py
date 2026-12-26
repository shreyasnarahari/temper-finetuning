"""Policies that replay a script, for goldens, wrong policies and model-free runs."""

from collections.abc import Iterable

from .domain import SandboxDomain, Turn
from .records import Message, ToolCall, ToolSpec


class ScriptExhaustedError(AssertionError):
    """The episode asked for a turn that the script does not have."""


def to_message(domain: SandboxDomain, turn: Turn) -> Message:
    if isinstance(turn, str):
        return Message(role="assistant", content=turn)
    calls = [
        ToolCall(id=f"scripted_{index}", name=domain.qualified(item.tool), arguments=item.args)
        for index, item in enumerate(turn)
    ]
    return Message(role="assistant", tool_calls=calls)


class ScriptedPolicy:
    """Plays turns in order. An unexpected extra turn is an error, never a silent repeat."""

    def __init__(self, turns: Iterable[Message]) -> None:
        self._turns = list(turns)
        self.played = 0

    @classmethod
    def of(cls, domain: SandboxDomain, turns: Iterable[Turn]) -> "ScriptedPolicy":
        return cls(to_message(domain, turn) for turn in turns)

    @property
    def finished(self) -> bool:
        return self.played == len(self._turns)

    async def act(self, messages: list[Message], tools: list[ToolSpec]) -> Message:
        if self.finished:
            raise ScriptExhaustedError(f"no turn {self.played + 1} in this script")
        self.played += 1
        return self._turns[self.played - 1].model_copy(deep=True)
