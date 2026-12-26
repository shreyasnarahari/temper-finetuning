"""How canonical records are written for a model, identically for every family.

mistral-common accepts only [a-zA-Z0-9_-] in tool names and exactly nine alphanumeric characters
in call IDs. Gemma's reference parser reads names as word characters. So the dot in "ops.get_flag"
travels as "__".
Training must render with the same mapping, or a model would learn names it never sees when served.
"""

import json
import re
from typing import Any

from temper_sandbox.core.hashing import canonical_json
from temper_sandbox.core.records import Message, ToolSpec

SEPARATOR = "__"
_CALL_ID = re.compile(r"^call_(\d{1,4})_(\d{1,4})$")


def wire_name(name: str) -> str:
    return name.replace(".", SEPARATOR, 1)


def canonical_name(name: str) -> str:
    """Undo wire_name. A name without a separator is returned as is and fails as an unknown tool."""
    return name.replace(SEPARATOR, ".", 1)


def wire_call_id(call_id: str) -> str:
    match = _CALL_ID.match(call_id)
    if match is None:
        raise ValueError(f"{call_id} is not a canonical call ID")
    return f"c{int(match[1]):04d}{int(match[2]):04d}"


def wire_tools(specs: list[ToolSpec]) -> list[dict[str, Any]]:
    """Declarations in a stable order, so the shared prompt prefix can be cached."""
    return [
        {
            "type": "function",
            "function": {
                "name": wire_name(spec.name),
                "description": spec.description,
                "parameters": json.loads(canonical_json(spec.parameters)),
            },
        }
        for spec in sorted(specs, key=lambda spec: spec.name)
    ]


def wire_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """OpenAI-style messages. Thinking is never sent back to the model."""
    wired = []
    for message in messages:
        row: dict[str, Any] = {"role": message.role, "content": message.content or ""}
        if message.tool_calls:
            row["tool_calls"] = [
                {
                    "id": wire_call_id(call.id),
                    "type": "function",
                    "function": {
                        "name": wire_name(call.name),
                        "arguments": canonical_json(call.arguments),
                    },
                }
                for call in message.tool_calls
            ]
        if message.role == "tool":
            assert message.tool_call_id is not None
            row["tool_call_id"] = wire_call_id(message.tool_call_id)
            row["name"] = wire_name(message.name or "")
        wired.append(row)
    return wired
