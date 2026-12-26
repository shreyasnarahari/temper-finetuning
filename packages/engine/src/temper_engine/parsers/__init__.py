"""Raw model text to canonical assistant messages, one parser per family.

A parser either returns a message or raises MalformedReplyError with the raw text. It never repairs
a broken call, because a repaired call would hide the mistake from training and evaluation.
"""

from collections.abc import Callable
from typing import Literal

from temper_sandbox.core.records import Message

from . import gemma, mistral

Family = Literal["gemma4", "ministral3"]
PARSER_VERSION = 1
PARSERS: dict[Family, Callable[[str], Message]] = {
    "gemma4": gemma.parse,
    "ministral3": mistral.parse,
}


def parse_reply(family: Family, text: str) -> Message:
    return PARSERS[family](text)
