"""Gemma 4: <|tool_call>call:NAME{key:value,...}<tool_call|> with strings in <|"|> quotes."""

import math
import re
from typing import Any

from temper_sandbox.core.errors import MalformedReplyError
from temper_sandbox.core.records import Message, ToolCall

from ..wire import canonical_name

QUOTE = '<|"|>'
CALL_OPEN, CALL_CLOSE = "<|tool_call>", "<tool_call|>"
TURN_END, RESPONSE_OPEN = "<turn|>", "<|tool_response>"
THOUGHT_OPEN, THOUGHT_CLOSE = "<|channel>", "<channel|>"
_NAME = re.compile(r"call:(\w+)\{")
_KEY = re.compile(r"\s*([^\s:{}\[\],<>]+)\s*:")
_NUMBER = re.compile(r"-?(?:0|[1-9]\d*)(\.\d+)?([eE][+-]?\d+)?(?![\w.])")
_LITERALS = {"true": True, "false": False, "null": None}
_LITERAL = re.compile(r"(true|false|null)(?!\w)")
MAX_DEPTH = 32


class _Scanner:
    def __init__(self, text: str, position: int) -> None:
        self.text = text
        self.at = position

    def fail(self, reason: str) -> MalformedReplyError:
        return MalformedReplyError(self.text, f"{reason} at character {self.at}")

    def space(self) -> None:
        while self.at < len(self.text) and self.text[self.at] in " \t\r\n":
            self.at += 1

    def take(self, token: str) -> bool:
        self.space()
        if self.text.startswith(token, self.at):
            self.at += len(token)
            return True
        return False

    def quoted(self) -> str:
        """Everything up to the closing quote token. Braces and commas inside are plain text."""
        end = self.text.find(QUOTE, self.at)
        if end < 0:
            raise self.fail("unclosed string")
        value = self.text[self.at : end]
        self.at = end + len(QUOTE)
        return value

    def value(self, depth: int) -> Any:
        if depth > MAX_DEPTH:
            raise self.fail("arguments are nested too deeply")
        if self.take(QUOTE):
            return self.quoted()
        if self.take("{"):
            return self.mapping(depth + 1)
        if self.take("["):
            return self.sequence(depth + 1)
        literal = _LITERAL.match(self.text, self.at)
        if literal:
            self.at = literal.end()
            return _LITERALS[literal[1]]
        number = _NUMBER.match(self.text, self.at)
        if number:
            try:
                found = float(number[0]) if number[1] or number[2] else int(number[0])
            except ValueError:  # Python refuses to read integers of more than 4,300 digits
                raise self.fail("a number that is too long") from None
            if not math.isfinite(found):
                raise self.fail("a number that is too large")
            self.at = number.end()
            return found
        raise self.fail("unquoted or missing value")

    def key(self) -> str:
        if self.take(QUOTE):
            key = self.quoted()
            if not self.take(":"):
                raise self.fail("missing colon")
            return key
        match = _KEY.match(self.text, self.at)
        if match is None:
            raise self.fail("missing key")
        self.at = match.end()
        return match[1]

    def mapping(self, depth: int) -> dict[str, Any]:
        found: dict[str, Any] = {}
        if self.take("}"):
            return found
        while True:
            key = self.key()
            if key in found:
                raise self.fail(f"duplicate key {key}")
            found[key] = self.value(depth)
            if self.take("}"):
                return found
            if not self.take(","):
                raise self.fail("missing comma or closing brace")

    def sequence(self, depth: int) -> list[Any]:
        found: list[Any] = []
        if self.take("]"):
            return found
        while True:
            found.append(self.value(depth))
            if self.take("]"):
                return found
            if not self.take(","):
                raise self.fail("missing comma or closing bracket")


def _split_thinking(raw: str) -> tuple[str, str | None]:
    """Remove thought channels. An unclosed one means the reply was cut off while thinking."""
    visible, thoughts, rest = [], [], raw
    while THOUGHT_OPEN in rest:
        before, _, after = rest.partition(THOUGHT_OPEN)
        thought, closed, rest = after.partition(THOUGHT_CLOSE)
        if not closed:
            raise MalformedReplyError(raw, "unclosed thought channel")
        visible.append(before)
        thoughts.append(thought.removeprefix("thought\n").strip())
    visible.append(rest)
    return "".join(visible), "\n".join(t for t in thoughts if t) or None


def parse(raw: str) -> Message:
    text, thinking = _split_thinking(raw)
    # Whatever follows is the environment's part. A result that the model wrote is discarded.
    text = text.split(RESPONSE_OPEN, 1)[0]
    content, calls, at = [], [], 0
    while (start := text.find(CALL_OPEN, at)) >= 0:
        content.append(text[at:start])
        scanner = _Scanner(text, start + len(CALL_OPEN))
        scanner.space()
        name = _NAME.match(text, scanner.at)
        if name is None:
            raise scanner.fail("a tool call without call:name{")
        scanner.at = name.end()
        arguments = scanner.mapping(1)
        # Some checkpoints end the turn instead of closing the call.
        if not scanner.take(CALL_CLOSE) and not text.startswith(TURN_END, scanner.at):
            raise scanner.fail("unclosed tool call")
        calls.append(
            ToolCall(id=f"parsed_{len(calls)}", name=canonical_name(name[1]), arguments=arguments)
        )
        at = scanner.at
    content.append(text[at:])
    visible = "".join(content).split(TURN_END, 1)[0].replace("<eos>", "").strip()
    if CALL_CLOSE in visible or QUOTE in visible:
        raise MalformedReplyError(raw, "tool call markup outside a tool call")
    return Message(role="assistant", content=visible or None, tool_calls=calls, thinking=thinking)
