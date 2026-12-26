"""NVIDIA When2Call training files: refusals and questions for SFT, reply pairs for DPO.

The answers were written by Mixtral 8x22B from APIGen and BFCL Live questions (NAACL 2025, section
2.2). The test files are evaluation data and never read here.
"""

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from temper_sandbox.core.hashing import stable_hash
from temper_sandbox.core.records import Message

from .base import (
    ImportedPreference,
    ImportedTool,
    ImportEnvelope,
    Lineage,
    argument_problem,
    as_object,
    behavior_of,
    check_calls,
    make_calls,
    malformed,
    parameter,
    tool_name,
    unique_tools,
)

DATASET = "nvidia/When2Call"
REVISION = "0582f7749df63a96fdc3070932e83e72396ace53"
LICENSE = "CC-BY-4.0"
CREDIT = "NVIDIA When2Call (Ross et al., NAACL 2025), derived from APIGen and BFCL Live"
GENERATORS = ["mistralai/Mixtral-8x22B-Instruct-v0.1"]
FILES = {
    "train_sft": (
        "train/when2call_train_sft.jsonl",
        "3eb20258557513579995ff55c09fcc33fabf2cd2004dea49dc3a0ba9880e631c",
    ),
    "train_pref": (
        "train/when2call_train_pref.jsonl",
        "d90637f108fabf1b097493c5818c3692e1d73140259d2f8e490536255e765bc4",
    ),
}
CAP = 3000
_CALLS = re.compile(r"\s*<TOOLCALL>(.*)</TOOLCALL>\s*", re.S)


def rows(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Rows have no ID in the source, so the line number names them."""
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle):
            yield number, json.loads(line)


def tool(raw: Any) -> ImportedTool:
    """Python type names become JSON Schema, and `required` moves to where the standard has it."""
    declared = as_object(raw, "malformed_tool")
    source = declared.get("parameters") or {}
    properties, optional = {}, set()
    for name, value in (source.get("properties") or {}).items():
        properties[name], may_miss = parameter(as_object(value, "malformed_tool"))
        if may_miss:
            optional.add(name)
    required = declared.get("required", source.get("required")) or []
    if not isinstance(required, list) or set(required) - set(properties):
        raise malformed("required_parameter_is_not_declared")
    return ImportedTool(
        name=tool_name(str(declared.get("name", ""))),
        description=str(declared.get("description", "")),
        parameters={
            "type": "object",
            "properties": properties,
            "required": [name for name in required if name not in optional],
        },
    )


def reply(raw: Any) -> Message:
    message = as_object(raw, "malformed_message")
    content = message.get("content")
    if message.get("role") != "assistant":
        raise malformed("reply_is_not_from_the_assistant")
    if not isinstance(content, str) or not content.strip():
        raise malformed("empty_reply")
    if "TOOLCALL>" not in content:
        return Message(role="assistant", content=content.strip())
    match = _CALLS.fullmatch(content)
    if match is None:
        raise malformed("malformed_call")
    try:
        found = json.loads(match[1])
        pairs = [
            (tool_name(item["name"]), as_object(item["arguments"], "malformed_call"))
            for item in found
        ]
    except (ValueError, KeyError, TypeError):
        raise malformed("malformed_call") from None
    if not pairs:
        raise malformed("malformed_call")
    return Message(role="assistant", tool_calls=make_calls(1, pairs))


def _prompt(row: dict[str, Any]) -> list[Message]:
    messages = row.get("messages") or []
    if [m.get("role") for m in messages] != ["user"] or not messages[0].get("content"):
        raise malformed("prompt_is_not_one_user_message")
    return [Message(role="user", content=messages[0]["content"])]


def _lineage(config: str, number: int, row: dict[str, Any]) -> Lineage:
    return Lineage(
        dataset=DATASET,
        config=config,
        revision=REVISION,
        file=FILES[config][0],
        split="train",
        row_key=str(number),
        row_sha256=stable_hash(row),
        generators=GENERATORS,
        credit=CREDIT,
    )


def convert_sft(item: tuple[int, dict[str, Any]]) -> ImportEnvelope:
    number, row = item
    if set(row) != {"tools", "messages"}:
        raise malformed("unexpected_fields")
    messages = row["messages"]
    if len(messages) != 2:
        raise malformed("not_a_single_exchange")
    prompt = _prompt({"messages": messages[:1]})
    answer = reply(messages[1])
    tools = unique_tools([tool(raw) for raw in row["tools"]])
    check_calls(answer.tool_calls, tools)
    return ImportEnvelope(
        example_id=f"when2call/train_sft/{number:05d}",
        source="when2call",
        license=LICENSE,
        behavior=behavior_of(answer),
        checks=["roles", "tool_schemas", "calls_match_declarations"],
        messages=[*prompt, answer],
        tools=tools,
        lineage=_lineage("train_sft", number, row),
    )


def _branch(raw: Any, prompt: list[Message]) -> Message:
    """A single reply, or a whole conversation that must start with the shared prompt."""
    if isinstance(raw, list):
        if _prompt({"messages": raw[:-1]}) != prompt:
            raise malformed("branches_have_different_prompts")
        raw = raw[-1]
    return reply(raw)


def convert_preference(item: tuple[int, dict[str, Any]]) -> ImportedPreference:
    number, row = item
    if set(row) != {"tools", "messages", "chosen_response", "rejected_response"}:
        raise malformed("unexpected_fields")
    prompt = _prompt(row)
    chosen = _branch(row["chosen_response"], prompt)
    rejected = _branch(row["rejected_response"], prompt)
    tools = unique_tools([tool(raw) for raw in row["tools"]])
    check_calls(chosen.tool_calls, tools)  # a rejected call may well be wrong
    declared = {item.name: item.parameters for item in tools}
    problems = {
        "undeclared_tool"
        if call.name not in declared
        else argument_problem(call.arguments, declared[call.name]) or ""
        for call in rejected.tool_calls
    } - {""}
    lineage = _lineage("train_pref", number, row)
    if problems:
        lineage.notes["rejected_call"] = ", ".join(sorted(problems))
    try:
        return ImportedPreference(
            example_id=f"when2call/train_pref/{number:05d}",
            source="when2call",
            license=LICENSE,
            checks=["roles", "shared_prompt", "tool_schemas", "chosen_calls_match_declarations"],
            prompt=prompt,
            chosen=[chosen],
            rejected=[rejected],
            chosen_behavior=behavior_of(chosen),
            rejected_behavior=behavior_of(rejected),
            tools=tools,
            lineage=lineage,
        )
    except ValidationError:
        raise malformed("identical_branches") from None
