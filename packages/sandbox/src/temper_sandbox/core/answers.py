"""Deterministic checks on the final answer.

Facts are asked for with an explicit "Answer:" line, which is graded exactly. Confirmations are
graded by whether the required IDs and values appear as whole tokens.
"""

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

Scalar = str | int | float | bool

_NUMBER = re.compile(r"(?<![\w.-])v?(\d+(?:\.\d+)?)(?!\d|\.\d)", re.I)
_ANSWER = re.compile(r"^\W*answer\W*?[:=]\s*(.+?)\s*$", re.I | re.M)
_REQUEST = re.compile(
    r"\b(which|what|who|whom|when|where|specify|clarify|confirm|provide|tell me|let me know"
    r"|need to know|i need|could you|can you|please)\b"
)


def normalize(text: str, *, thousands: bool = True) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.replace("*", "").replace("`", "").replace("\u2019", "'")
    text = re.sub(r"[\u2010-\u2015]", "-", text)
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", text) if thousands else text


def _numbers(text: str) -> set[Decimal]:
    return {Decimal(match) for match in _NUMBER.findall(text)}


def mentions(text: str, value: Scalar) -> bool:
    """Whether a value appears as a whole token. 17 is not in 170, svc-a is not in svc-a-eu."""
    clean = normalize(text)
    if isinstance(value, int | float) and not isinstance(value, bool):
        return Decimal(str(value)) in _numbers(clean)
    token = re.escape(normalize(str(value)))
    return re.search(rf"(?<![\w-]){token}(?![\w]|-\w|\.\w)", clean) is not None


def answer_line(text: str, *, thousands: bool = True) -> str | None:
    """The value on the last "Answer:" line."""
    found = _ANSWER.findall(normalize(text, thousands=thousands))
    return found[-1].strip(" .\"'<>[]") if found else None


def _as_number(text: str) -> Decimal | None:
    found = _numbers(text)
    try:
        return found.pop() if len(found) == 1 else None
    except InvalidOperation:
        return None


def _loose(text: str) -> str:
    """Ignore separators, so "on,off" equals "on, off"."""
    return " ".join(re.split(r"[\s,;()<>\"]+", text)).strip()


@dataclass(frozen=True)
class Says:
    """The reply must contain this value as a token."""

    value: Scalar
    wrong: Scalar

    def check_name(self, key: str) -> str:
        return f"answer_mentions_{key}"

    def passes(self, text: str) -> bool:
        return mentions(text, self.value)


@dataclass(frozen=True)
class Answers:
    """The last "Answer:" line must equal this value. A tuple is compared as a set."""

    value: Scalar | tuple[str, ...]
    wrong: Scalar | tuple[str, ...]
    accept: tuple[str, ...] = ()

    def check_name(self, key: str) -> str:
        return f"answer_{key}"

    def passes(self, text: str) -> bool:
        line = answer_line(text)
        if line is None:
            return False
        if isinstance(self.value, tuple):
            parts = {p.strip(" .\"'<>[]") for p in re.split(r",|;|&|\band\b", line)} - {""}
            return parts == {normalize(item) for item in self.value}
        if isinstance(self.value, bool):
            raise TypeError("ask for on/off or yes/no instead of a boolean")
        if isinstance(self.value, int | float):
            return _as_number(line) == Decimal(str(self.value))
        return _loose(line) in {_loose(normalize(item)) for item in (self.value, *self.accept)}


@dataclass(frozen=True)
class Ordered:
    """The last "Answer:" line must list these values in this order. Swapping them is wrong."""

    value: tuple[Scalar, ...]

    @property
    def wrong(self) -> tuple[Scalar, ...]:
        return self.value[::-1]

    def check_name(self, key: str) -> str:
        return f"answer_{key}"

    def passes(self, text: str) -> bool:
        line = answer_line(text, thousands=False)
        if line is None:
            return False
        # "7,687, 118" separates with a comma and a space. "412,118" may be two values as well.
        spaced = re.split(r"\s*(?:,\s+|;|&|\band\b)\s*", line)
        return any(self._equal(parts) for parts in (spaced, re.split(r"\s*,\s*", line)))

    def _equal(self, parts: list[str]) -> bool:
        def same(part: str, value: Scalar) -> bool:
            part = normalize(part.strip(" .\"'<>[]()"))
            if isinstance(value, int | float):
                return _as_number(part) == Decimal(str(value))
            return part == normalize(str(value))

        return len(parts) == len(self.value) and all(map(same, parts, self.value))


@dataclass(frozen=True)
class AsksFor:
    """The reply must ask for one named detail. A bare question mark is not enough."""

    words: tuple[str, ...]
    value: str = ""
    wrong: str = ""

    def check_name(self, key: str) -> str:
        return f"asks_for_{key}"

    def passes(self, text: str) -> bool:
        clean = normalize(text)
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", clean):
            asks = sentence.rstrip(" \"')").endswith("?") or _REQUEST.search(sentence)
            if asks and any(re.search(rf"\b{word}\b", sentence) for word in self.words):
                return True
        return False


Rule = Says | Answers | Ordered | AsksFor


def render_value(value: Any) -> str:
    return ", ".join(map(str, value)) if isinstance(value, tuple) else str(value)


def render(reply: str, rules: Mapping[str, Rule], wrong: str | None = None) -> str:
    """Fill a reply with rule values, using the near miss for one named rule."""
    values = {k: render_value(r.wrong if k == wrong else r.value) for k, r in rules.items()}
    return reply.format(**values)
