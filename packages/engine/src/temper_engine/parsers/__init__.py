"""Raw model text to canonical assistant messages, one parser per family.

A parser either returns a message or raises MalformedReplyError with the raw text. It never repairs
a broken call, because a repaired call would hide the mistake from training and evaluation.
"""

from collections.abc import Callable
from typing import Literal

from temper_sandbox.core.errors import MalformedReplyError
from temper_sandbox.core.hashing import canonical_json
from temper_sandbox.core.records import Message

from . import gemma, mistral

Family = Literal["gemma4", "ministral3"]
PARSER_VERSION = 1
PARSERS: dict[Family, Callable[[str], Message]] = {
    "gemma4": gemma.parse,
    "ministral3": mistral.parse,
}


def parse_reply(family: Family, text: str) -> Message:
    """A message that can also be sent back and stored. JSON has no infinity, and UTF-8 has no half
    of a surrogate pair, but a model can write both."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        clean = text.encode("utf-8", "replace").decode("utf-8")
        raise MalformedReplyError(clean, "the text is not valid Unicode") from None
    message = PARSERS[family](text)
    try:
        canonical_json([call.arguments for call in message.tool_calls]).encode("utf-8")
    except (ValueError, RecursionError) as error:
        raise MalformedReplyError(text, f"a value that JSON cannot hold: {error}") from None
    return message
