"""Canonical messages to one model's training text, with the parts the model itself writes marked.

The text is what the server would build at inference, reply after reply. Spans come from rendering
each prompt and each reply separately, not from searching for role markers, so a marker that a user
typed can never start a supervised span.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import jinja2
from temper_engine.parsers import parse_reply
from temper_engine.wire import wire_messages, wire_tools
from temper_sandbox.core.errors import MalformedReplyError
from temper_sandbox.core.records import Message

from .families import TextFamily

_NO_SYSTEM = "\x00no system prompt\x00"


class RenderError(ValueError):
    """This conversation cannot be turned into training text. The reason is a short fixed name."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass(frozen=True)
class Rendered:
    text: str
    spans: tuple[tuple[int, int], ...]  # characters that the model writes, terminator included
    replies: tuple[Message, ...]  # the message behind each span


def normalize(family: TextFamily, messages: Sequence[Message]) -> list[Message]:
    """Drop thinking, and for Gemma the text beside a call.

    Gemma's template prints that text after the tool results, where the model would not have written
    it. When such a message is the last one, it even closes the turn before the model may continue.
    """
    found = []
    for message in messages:
        content = message.content
        if message.role == "assistant":
            content = (content or "").strip() or None
            if message.tool_calls and family.spec.parser == "gemma4":
                content = None
            if content is None and not message.tool_calls:
                raise RenderError("empty_reply")
        found.append(message.model_copy(update={"content": content, "thinking": None}))
    return found


def _wire(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """vLLM decodes the argument text before it applies a template. Mistral's own tokenizer writes
    it back with spaces after colons and commas, and so does the template's tojson."""
    rows = wire_messages(list(messages))
    for row in rows:
        for call in row.get("tool_calls", ()):
            call["function"]["arguments"] = json.loads(call["function"]["arguments"])
    return rows


class _Renderer:
    def __init__(self, family: TextFamily, tools: Sequence[Any]) -> None:
        self.family = family
        # Imported tools have the same three fields as ToolSpec, and the same order applies.
        self.tools = wire_tools(list(tools)) or None

    def __call__(self, messages: Sequence[Message], prompt: bool = False) -> str:
        spec, rows = self.family.spec, _wire(messages)
        markers = spec.system_markers
        absent = markers is not None and (not rows or rows[0]["role"] != "system")
        if absent:
            rows.insert(0, {"role": "system", "content": _NO_SYSTEM})
        try:
            text = self.family.template.render(
                messages=rows,
                tools=self.tools,
                bos_token=spec.bos or "",
                eos_token=spec.eos,
                add_generation_prompt=prompt,
                **spec.options,
            )
        except jinja2.TemplateError as error:
            raise RenderError("template_refused", str(error)) from None
        if absent and markers is not None:
            text = text.replace(f"{markers[0]}{_NO_SYSTEM}{markers[1]}", "", 1)
        return text


def inference_prompt(family: TextFamily, messages: Sequence[Message], tools: Sequence[Any]) -> str:
    """What the server feeds the model before its next reply."""
    return _Renderer(family, tools)(normalize(family, messages), prompt=True)


def render(
    family: TextFamily, messages: Sequence[Message], tools: Sequence[Any], raw_tail: bool = False
) -> Rendered:
    """`raw_tail` is for a rejected branch that ends in a malformed reply. That reply has no parsed
    form to compare with, so it must appear exactly as the model wrote it."""
    # Prompts are rendered without the tool declarations, which are long and always the same. They
    # stand before the first reply, so they only shift every position. That is checked below.
    draw, spec = _Renderer(family, ()), family.spec
    clean = normalize(family, messages)
    whole, complete = draw(clean), _Renderer(family, tools)(clean)
    shift = len(complete) - len(whole)
    pieces: list[str] = []
    spans: list[tuple[int, int]] = []
    replies: list[Message] = []
    copied = length = 0
    for index, message in enumerate(clean):
        if message.role != "assistant":
            continue
        prompt = draw(clean[:index], prompt=True)
        # The finished conversation leaves the primer out, so it is put back where a prompt has it.
        primer = spec.primer if spec.primer and prompt.endswith(spec.primer) else ""
        start = len(prompt) - len(primer)
        reply = draw(clean[: index + 1])[start:].rstrip("\n")
        if not whole.startswith(prompt[:start]) or not whole.startswith(reply, start):
            raise RenderError("prompt_mismatch", f"reply {index} is not a continuation")
        if not reply.endswith(spec.terminators):
            raise RenderError("no_terminator", f"reply {index} ends with {reply[-20:]!r}")
        pieces += [whole[copied:start], primer, reply]
        length += start - copied + len(primer)
        spans.append((length, length + len(reply)))
        length += len(reply)
        copied = start + len(reply)
        replies.append(message)
        if raw_tail and index == len(clean) - 1:
            _require_verbatim(family, messages[index].content or "", reply)
        else:
            _require_round_trip(family, message, reply)
    if not spans:
        raise RenderError("no_reply")
    first = next(i for i, message in enumerate(clean) if message.role == "assistant")
    opening = len(draw(clean[:first], prompt=True).removesuffix(spec.primer))
    if not complete.endswith(whole[opening:]) or len(complete) < shift + opening:
        raise RenderError("prompt_mismatch", "the tool declarations change a later turn")
    text = complete[: shift + opening] + "".join([*pieces, whole[copied:]])[opening:]
    spans = [(start + shift, end + shift) for start, end in spans]
    return Rendered(text, tuple(spans), tuple(replies))


def _require_round_trip(family: TextFamily, message: Message, reply: str) -> None:
    """The parser that reads the served model must read the target back as the same message."""
    if family.spec.parser is None:
        return
    try:
        parsed = parse_reply(family.spec.parser, reply)
    except MalformedReplyError as error:
        raise RenderError("unparsable_reply", error.reason) from None
    if (parsed.content, _calls(parsed)) != (message.content, _calls(message)):
        raise RenderError("changed_by_round_trip")


# A malformed reply may contain broken call syntax, but nothing that opens or closes a turn.
_TURN_MARKERS = {
    "gemma4": ("<|turn>", "<turn|>", "<|tool_response>", "<tool_response|>", "<bos>", "<eos>"),
    "ministral3": ("[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[TOOL_RESULTS]", "<s>", "</s>"),
}


def _require_verbatim(family: TextFamily, raw: str, reply: str) -> None:
    ending = next(end for end in family.spec.terminators if reply.endswith(end))
    markers = _TURN_MARKERS[family.spec.parser] if family.spec.parser else ()
    if reply.removesuffix(ending) != raw or any(marker in raw for marker in markers):
        raise RenderError("malformed_reply_is_not_trainable")


def _calls(message: Message) -> list[tuple[str, Any]]:
    return [(call.name, call.arguments) for call in message.tool_calls]
