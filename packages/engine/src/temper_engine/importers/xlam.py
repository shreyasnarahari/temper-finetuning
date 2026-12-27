"""Salesforce xLAM function calling 60k (APIGen): one request answered by one round of calls.

The repository is gated and its card limits the release to research. The owner accepted both, so
`configs/data/imports-v2.yaml` includes it. A model trained on these rows carries the same limit.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from temper_sandbox.core.hashing import stable_hash
from temper_sandbox.core.records import Message

from .base import (
    ImportedTool,
    ImportEnvelope,
    Lineage,
    as_object,
    check_calls,
    make_calls,
    malformed,
    parameter,
    tool_name,
    unique_tools,
)

DATASET = "Salesforce/xlam-function-calling-60k"
REVISION = "26d14ebfe18b1f7b524bd39b404b50af5dc97866"
LICENSE = "CC-BY-4.0"
FILE = "xlam_function_calling_60k.json"
CREDIT = "APIGen (Liu et al., 2024). The dataset card limits this release to research"
CAP = 3000
DEEPSEEK_ROWS = 33_659  # IDs below this came from DeepSeek, the rest from Mixtral (dataset card)


def rows(path: Path) -> Iterator[dict[str, Any]]:
    yield from json.loads(path.read_text("utf-8"))


def tool(raw: Any) -> ImportedTool:
    declared = as_object(raw, "malformed_tool")
    properties, required = {}, []
    for name, value in as_object(declared.get("parameters") or {}, "malformed_tool").items():
        value = as_object(value, "malformed_tool")
        properties[name], optional = parameter(value)
        # Some rows mark a parameter as required, others only say which ones are optional.
        if value.get("required", not optional and "default" not in value):
            required.append(name)
    return ImportedTool(
        name=tool_name(str(declared.get("name", ""))),
        description=str(declared.get("description", "")),
        parameters={"type": "object", "properties": properties, "required": required},
    )


def _list(value: Any, reason: str) -> list[Any]:
    try:
        found = json.loads(value) if isinstance(value, str) else value
    except ValueError:
        raise malformed(reason) from None
    if not isinstance(found, list) or not found:
        raise malformed(reason)
    return found


def convert(row: dict[str, Any]) -> ImportEnvelope:
    identifier, query = row.get("id"), row.get("query")
    if not isinstance(identifier, int) or not isinstance(query, str) or not query.strip():
        raise malformed("missing_id_or_query")
    tools = unique_tools([tool(raw) for raw in _list(row.get("tools"), "malformed_tool")])
    pairs = []
    for raw in _list(row.get("answers"), "malformed_call"):
        answer = as_object(raw, "malformed_call")
        arguments = as_object(answer.get("arguments"), "malformed_call")
        pairs.append((tool_name(str(answer.get("name", ""))), arguments))
    calls = make_calls(1, pairs)
    check_calls(calls, tools)
    deepseek = identifier < DEEPSEEK_ROWS
    return ImportEnvelope(
        example_id=f"xlam/{identifier:05d}",
        source="xlam",
        license=LICENSE,
        behavior="call",
        checks=["tool_schemas", "calls_match_declarations"],
        messages=[
            Message(role="user", content=query),
            Message(role="assistant", tool_calls=calls),
        ],
        tools=tools,
        lineage=Lineage(
            dataset=DATASET,
            config="dataset",
            revision=REVISION,
            file=FILE,
            split="train",
            row_key=str(identifier),
            row_sha256=stable_hash(row),
            generators=[
                "deepseek-ai/DeepSeek-V2-Chat"
                if deepseek
                else "mistral-community/Mixtral-8x22B-v0.1"
            ],
            credit=CREDIT,
        ),
    )
