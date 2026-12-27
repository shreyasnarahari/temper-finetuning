"""Token IDs and labels. A label is kept only for tokens that the model itself has to write.

Supervised: call syntax, arguments, text, and the token that ends the turn (`<turn|>`, or
`<|tool_response>` after a Gemma call, or `</s>`). Not supervised: system, user and tool text, role
headers, Gemma's empty thought channel, and the newline after `<turn|>`.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from temper_sandbox.core.records import Message

from .families import TextFamily
from .render import Rendered, RenderError, render

IGNORE = -100


@dataclass(frozen=True)
class Example:
    input_ids: list[int]
    labels: list[int]
    spans: tuple[tuple[int, int], ...]  # token ranges, one per reply

    @property
    def supervised(self) -> int:
        """Labels that can be predicted. The first token has nothing before it."""
        return sum(label != IGNORE for label in self.labels[1:])


def mask(family: TextFamily, rendered: Rendered) -> Example:
    encoded = family.tokenizer.encode(rendered.text, add_special_tokens=False)
    ids, offsets = encoded.ids, encoded.offsets
    labels = [IGNORE] * len(ids)
    spans = []
    position = 0
    for start, end in rendered.spans:
        while position < len(ids) and offsets[position][0] < start:
            position += 1
        first = position
        while position < len(ids) and offsets[position][1] <= end and offsets[position][0] < end:
            labels[position] = ids[position]
            position += 1
        # A token that crosses the border would mix our text with the model's.
        crosses = (
            first == position
            or offsets[first][0] != start
            or offsets[position - 1][1] != end
            or (first > 0 and offsets[first - 1][1] > start)
        )
        if crosses:
            raise RenderError("token_crosses_a_border", f"characters {start} to {end}")
        spans.append((first, position))
    if family.spec.bos is not None:
        bos = family.token_id(family.spec.bos)
        if ids[0] != bos or ids.count(bos) != 1:
            raise RenderError("not_exactly_one_bos")
    example = Example(ids, labels, tuple(spans))
    if not example.supervised:
        raise RenderError("nothing_supervised")
    return example


def build(
    family: TextFamily, messages: Sequence[Message], tools: Sequence[Any], raw_tail: bool = False
) -> Example:
    return mask(family, render(family, messages, tools, raw_tail))


def only_from(example: Example, first_reply: int) -> Example:
    """Ignore the replies before this one, which both branches of a pair share."""
    kept = example.spans[first_reply:]
    if not kept:
        raise RenderError("nothing_supervised")
    labels = [IGNORE] * len(example.labels)
    for start, end in kept:
        labels[start:end] = example.labels[start:end]
    return Example(example.input_ids, labels, kept)


def show(family: TextFamily, example: Example) -> str:
    """Readable text in which every ignored token is an underscore."""
    parts = []
    position = 0
    for start, end in example.spans:
        parts.append("_" * (start - position))
        parts.append(
            family.tokenizer.decode(example.input_ids[start:end], skip_special_tokens=False)
        )
        position = end
    return "".join([*parts, "_" * (len(example.input_ids) - position)])
