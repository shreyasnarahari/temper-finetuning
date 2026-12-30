"""Ministral 3: [TOOL_CALLS]name[ARGS]{json}, repeated for parallel calls."""

import json
import math
import re
from typing import Any

from temper_sandbox.core.errors import MalformedReplyError
from temper_sandbox.core.records import Message, ToolCall

from ..wire import canonical_name

CALLS, ARGS, END = "[TOOL_CALLS]", "[ARGS]", "</s>"
_NAME = re.compile(r"\s*([a-zA-Z0-9_-]{1,64})\s*\[ARGS\]\s*")
_THINK = re.compile(r"\[THINK\](.*?)\[/THINK\]", re.S)
_CONTROL = (ARGS, "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[AVAILABLE_TOOLS]")


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError("duplicate key")
    return found


def _refuse(value: str) -> Any:
    raise ValueError(f"{value} is not JSON")


def _finite(value: str) -> float:
    number = float(value)
    return number if math.isfinite(number) else _refuse(value)


_DECODER = json.JSONDecoder(object_pairs_hook=_unique, parse_constant=_refuse, parse_float=_finite)


def parse(raw: str) -> Message:
    thoughts = [thought.strip() for thought in _THINK.findall(raw)]
    text = _THINK.sub("", raw).split(END, 1)[0]
    content, _, rest = text.partition(CALLS)
    calls: list[ToolCall] = []
    remaining = CALLS + rest if CALLS in text else ""
    while remaining:
        if not remaining.startswith(CALLS):
            raise MalformedReplyError(raw, "text after a tool call")
        name = _NAME.match(remaining, len(CALLS))
        if name is None:
            raise MalformedReplyError(raw, "a tool call without name[ARGS]")
        try:
            arguments, end = _DECODER.raw_decode(remaining, name.end())
        except (ValueError, RecursionError) as error:
            raise MalformedReplyError(raw, f"invalid arguments: {error}") from None
        if not isinstance(arguments, dict):
            raise MalformedReplyError(raw, "arguments are not an object")
        calls.append(
            ToolCall(id=f"parsed_{len(calls)}", name=canonical_name(name[1]), arguments=arguments)
        )
        remaining = remaining[end:].lstrip()
    if any(token in content for token in _CONTROL):
        raise MalformedReplyError(raw, "tool call markup outside a tool call")
    return Message(
        role="assistant",
        content=content.strip() or None,
        tool_calls=calls,
        thinking="\n".join(t for t in thoughts if t) or None,
    )
