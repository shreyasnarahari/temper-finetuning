"""Toucan-1.5M: conversations with real MCP servers.

A configuration names the model that acted, not the one that wrote the question. About one question
in seven of the first Kimi-K2 file came from a Qwen model. Each row lists the models of all its
generation steps, and a prohibited one in any step excludes the row.
"""

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from temper_sandbox.core.hashing import stable_hash
from temper_sandbox.core.records import Message, TranscriptError, validate_transcript

from ..provenance import prohibited
from .base import (
    ImportedTool,
    ImportEnvelope,
    Lineage,
    Rejection,
    as_object,
    behavior_of,
    check_calls,
    make_calls,
    malformed,
    tool_name,
    unique_tools,
)

DATASET = "Agent-Ark/Toucan-1.5M"
REVISION = "0df3cf37f2abefb380370cfb02eabea2a35ae782"
LICENSE = "Apache-2.0"
CREDIT = "Toucan-1.5M (Xu et al., 2025)"
CAP = 6000
CONFIGS = ("Kimi-K2", "OSS")
# Step 4 writes the trajectory. The last Kimi-K2 files were finished by GPT-OSS, so a configuration
# does not name its only actor. Either of the two is allowed.
ACTORS = ("kimi-k2", "gpt-oss-120b")
ACTING_STEP = "4"
# The highest tier with enough rows. Fewer than 1% score 5 for both completeness and conciseness.
MIN_COMPLETENESS, MIN_OVERALL = 5, 4.5
MAX_CHARACTERS = 24_000  # about 6,000 tokens, the shortest context that M4 trains with
COLUMNS = [
    "uuid",
    "subset_name",
    "messages",
    "response_quality_assessment",
    "metadata",
]

_KIMI = re.compile(r"<\|im_system\|>tool_declare<\|im_middle\|>(.*?)<\|im_end\|>", re.S)
# The preamble first mentions an empty "<tools></tools>", so the block must start on a new line.
_HERMES = re.compile(r"<tools>\n(.*?)\n</tools>", re.S)
# The fixed text around a Hermes declaration. Our own format replaces it.
_HERMES_FRAME = re.compile(
    r"# Tools\s+You may call one or more functions to assist with the user query\.\s+"
    r"You are provided with function signatures within <tools></tools> XML tags:\s+"
    r"<tools>.*?</tools>\s+"
    r"For each function call, return a json object with function name and arguments within "
    r"<tool_call></tool_call> XML tags:\s+<tool_call>.*?</tool_call>",
    re.S,
)


def rows(path: Path, config: str) -> Iterator[dict[str, Any]]:
    import pyarrow.parquet as pq

    source = pq.ParquetFile(path)
    for batch in source.iter_batches(batch_size=500, columns=COLUMNS):
        for row in batch.to_pylist():
            yield {**row, "config": config, "file": f"{config}/{path.name}"}


def generators(metadata: dict[str, Any]) -> list[tuple[str, str]]:
    """(Generation step, model) as recorded by the authors. A step can occur several times."""
    found = []
    for entry in metadata.get("synthetic_data_gen_configs") or []:
        settings = entry.get("generation_params") or {}
        model = settings.get("model_path") or entry.get("model") or ""
        found.append((str(settings.get("step")), str(model)))
    return found


def _check_provenance(config: str, steps: list[tuple[str, str]]) -> None:
    if config not in CONFIGS:
        raise Rejection("provenance", "configuration_not_allowed")
    acting = [name.lower() for step, name in steps if step.split(".")[0] == ACTING_STEP]
    if not acting or not all(name for _, name in steps):
        raise Rejection("provenance", "unidentified_generator")
    if prohibited(name for _, name in steps):
        raise Rejection("provenance", "prohibited_generator")
    if not all(any(actor in name for actor in ACTORS) for name in acting):
        raise Rejection("provenance", "unexpected_generator")


def split_system(text: str) -> tuple[list[Any], str]:
    """Tool declarations from the system message, and the instructions that remain."""
    try:
        if match := _KIMI.search(text):
            declared = json.loads(match[1])
            rest = text[: match.start()] + text[match.end() :]
        elif match := _HERMES.search(text):
            declared = [json.loads(line) for line in match[1].splitlines() if line.strip()]
            rest, framed = _HERMES_FRAME.subn("", text, count=1)
            if not framed:
                raise malformed("unknown_tool_preamble")
        else:
            raise malformed("no_tool_declarations")
    except ValueError:
        raise malformed("malformed_tool") from None
    if not isinstance(declared, list) or not declared:
        raise malformed("malformed_tool")
    return declared, rest.strip()


def tool(raw: Any) -> ImportedTool:
    function = as_object(as_object(raw, "malformed_tool").get("function"), "malformed_tool")
    parameters = as_object(function.get("parameters") or {}, "malformed_tool")
    parameters = {key: value for key, value in parameters.items() if key != "$schema"}
    if parameters.setdefault("type", "object") != "object":
        raise malformed("malformed_tool")
    if not isinstance(parameters.setdefault("properties", {}), dict):
        raise malformed("malformed_tool")
    return ImportedTool(
        name=tool_name(str(function.get("name", ""))),
        description=str(function.get("description") or ""),
        parameters=parameters,
    )


def conversation(raw: list[dict[str, Any]], names: dict[str, str]) -> list[Message]:
    """Join the pieces of each assistant turn and link every result to its call.

    The source splits a turn into thinking, text and one message per call, and results carry only
    the tool's name. They are matched in order, and any mismatch refuses the row.
    """
    messages: list[Message] = []
    step, at = 0, 0
    while at < len(raw):
        role = raw[at].get("role")
        if role in ("system", "user"):
            messages.append(Message(role=role, content=raw[at].get("content") or ""))
            at += 1
            continue
        if role != "assistant":
            raise malformed("unmatched_result")
        texts, thoughts, pairs = [], [], []
        while at < len(raw) and raw[at].get("role") == "assistant":
            piece = raw[at]
            texts.append(piece.get("content") or "")
            thoughts.append(piece.get("reasoning_content") or "")
            if call := piece.get("function_call"):
                name = str(call.get("name"))
                if name not in names:
                    raise malformed("undeclared_tool")
                pairs.append((names[name], as_object(call.get("arguments"), "malformed_call")))
            elif pairs and texts[-1].strip():
                raise malformed("text_after_a_call")
            at += 1
        step += 1
        calls = make_calls(step, pairs)
        messages.append(
            Message(
                role="assistant",
                content="\n\n".join(t.strip() for t in texts if t.strip()) or None,
                tool_calls=calls,
                thinking="\n\n".join(t.strip() for t in thoughts if t.strip()) or None,
            )
        )
        for call in calls:
            result = raw[at] if at < len(raw) else {}
            if result.get("role") != "function" or names.get(result.get("name")) != call.name:
                raise malformed("unmatched_result")
            messages.append(
                Message(
                    role="tool",
                    content=result.get("content") or "",
                    tool_call_id=call.id,
                    name=call.name,
                )
            )
            at += 1
    return messages


def _check_quality(raw: str) -> dict[str, str]:
    if not raw:
        raise malformed("not_rated")  # the whole "irrelevant" subset
    try:
        found = json.loads(raw)
        completeness = found["completeness"]["score"]
        overall = found["overall_score"]
        if completeness < MIN_COMPLETENESS or overall < MIN_OVERALL:
            raise malformed("below_the_quality_tier")
    except (ValueError, KeyError, TypeError):
        raise malformed("unreadable_quality") from None
    return {"completeness": str(completeness), "overall_score": str(overall)}


def convert(row: dict[str, Any]) -> ImportEnvelope:
    quality = _check_quality(row["response_quality_assessment"])
    try:
        raw, metadata = json.loads(row["messages"]), json.loads(row["metadata"])
    except (ValueError, TypeError):
        raise malformed("malformed_row") from None
    if len(row["messages"]) > MAX_CHARACTERS:
        raise malformed("too_long")
    if not raw or raw[0].get("role") != "system":
        raise malformed("no_tool_declarations")
    declared, instructions = split_system(raw[0].get("content") or "")
    tools = unique_tools([tool(item) for item in declared])
    names = {
        str(item["function"]["name"]): made.name for item, made in zip(declared, tools, strict=True)
    }
    system = [{"role": "system", "content": instructions}] if instructions else []
    try:
        messages = conversation([*system, *raw[1:]], names)
        validate_transcript(messages)
    except (TranscriptError, ValidationError):
        raise malformed("malformed_conversation") from None
    if not any(m.role == "user" for m in messages):
        raise malformed("malformed_conversation")
    last = messages[-1]
    if last.role != "assistant" or last.tool_calls or not (last.content or "").strip():
        raise malformed("no_final_answer")
    called = [call for m in messages for call in m.tool_calls]
    check_calls(called, tools)
    steps = generators(metadata)
    _check_provenance(row["config"], steps)
    return ImportEnvelope(
        example_id=f"toucan/{row['config']}/{row['uuid']}",
        source="toucan",
        license=LICENSE,
        behavior="call" if called else behavior_of(last),
        checks=["tool_schemas", "results_match_calls", "calls_match_declarations", "final_answer"],
        messages=messages,
        tools=tools,
        lineage=Lineage(
            dataset=DATASET,
            config=row["config"],
            revision=REVISION,
            file=row["file"],
            split="train",
            row_key=row["uuid"],
            row_sha256=stable_hash({key: row[key] for key in COLUMNS}),
            generators=sorted({name for _, name in steps}),
            credit=CREDIT,
            notes={
                "subset": row["subset_name"],
                "user_turns": str(sum(m.role == "user" for m in messages)),
                **quality,
            },
        ),
    )
