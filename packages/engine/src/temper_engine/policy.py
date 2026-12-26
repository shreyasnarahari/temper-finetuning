"""Scripted policies for running every flow without a model."""

from collections.abc import Sequence

from temper_sandbox.core.records import Message, ToolSpec


class FakePolicy:
    """Replays canonical assistant turns in order and fails when the script runs out."""

    def __init__(self, turns: Sequence[Message]) -> None:
        if any(turn.role != "assistant" for turn in turns):
            raise ValueError("a policy can only produce assistant turns")
        self._turns = [turn.model_copy(deep=True) for turn in turns]
        self._next = 0

    async def act(self, messages: list[Message], tools: list[ToolSpec]) -> Message:
        if self._next >= len(self._turns):
            raise IndexError("the scripted policy has no turns left")
        turn = self._turns[self._next]
        self._next += 1
        return turn.model_copy(deep=True)
