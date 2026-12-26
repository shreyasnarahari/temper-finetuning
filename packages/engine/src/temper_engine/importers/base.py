"""What every importer shares: records, schema conversion, checks and row accounting.

An imported row was never executed here. It carries `verification_scope: structural` and an empty
verdict, so it can never be mistaken for a row that the sandbox verified.
"""

import json
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator
from temper_sandbox.core.hashing import canonical_json, stable_hash
from temper_sandbox.core.records import Message, Record, Source, ToolCall

from ..overlap import EvaluationIndex
from ..similarity import DuplicateIndex, calls_hash

CONVERTER = 1
Behavior = Literal["direct", "refuse", "clarify", "call"]
# Every raw row ends in exactly one of these. The checks run in this order.
STAGES = ("structural", "provenance", "overlap", "duplicate", "surplus", "selected")
Stage = Literal["structural", "provenance", "overlap"]


class Rejection(Exception):
    """This row cannot be used. Counted by stage and reason."""

    def __init__(self, stage: Stage, reason: str) -> None:
        super().__init__(f"{stage}: {reason}")
        self.stage = stage
        self.reason = reason


def malformed(reason: str) -> Rejection:
    return Rejection("structural", reason)


class ImportedTool(Record):
    """A declaration whose name survives both model families' formats and `temper_engine.wire`."""

    name: str = Field(pattern=r"^[A-Za-z0-9_]{1,64}$")
    description: str
    parameters: dict[str, Any]

    @field_validator("name")
    @classmethod
    def _no_separator(cls, name: str) -> str:
        if "__" in name:
            raise ValueError("a double underscore would be read as a domain separator")
        return name


class Lineage(Record):
    dataset: str
    config: str
    revision: str
    file: str
    split: str
    row_key: str
    row_sha256: str
    generators: list[str]
    credit: str = ""
    notes: dict[str, str] = Field(default_factory=dict)
    converter: int = CONVERTER


class ImportEnvelope(Record):
    schema_version: Literal[1] = 1
    example_id: str
    verification_scope: Literal["structural"] = "structural"
    verdict: None = None
    sandbox_hash: None = None
    source: Source
    license: str
    behavior: Behavior
    checks: list[str]
    messages: list[Message] = Field(min_length=2)
    tools: list[ImportedTool]
    lineage: Lineage

    @property
    def branches(self) -> list[list[Message]]:
        return [self.messages]


class ImportedPreference(Record):
    """Two replies to one prompt. The source's preference is kept, not a verdict of ours."""

    schema_version: Literal[1] = 1
    example_id: str
    verification_scope: Literal["structural"] = "structural"
    verdict: None = None
    source: Source
    license: str
    checks: list[str]
    prompt: list[Message] = Field(min_length=1)
    chosen: list[Message] = Field(min_length=1)
    rejected: list[Message] = Field(min_length=1)
    chosen_behavior: Behavior
    rejected_behavior: Behavior
    tools: list[ImportedTool]
    lineage: Lineage

    @model_validator(mode="after")
    def _branches_differ(self) -> "ImportedPreference":
        if self.chosen == self.rejected:
            raise ValueError("chosen and rejected are identical")
        return self

    @property
    def branches(self) -> list[list[Message]]:
        return [[*self.prompt, *self.chosen], [*self.prompt, *self.rejected]]


Example = ImportEnvelope | ImportedPreference


# Names and schemas

_PYTHON_TYPES: dict[str, dict[str, Any]] = {
    "str": {"type": "string"},
    "string": {"type": "string"},
    "int": {"type": "integer"},
    "integer": {"type": "integer"},
    "float": {"type": "number"},
    "number": {"type": "number"},
    "bool": {"type": "boolean"},
    "boolean": {"type": "boolean"},
    "list": {"type": "array"},
    "array": {"type": "array"},
    "set": {"type": "array"},
    "tuple": {"type": "array"},
    "dict": {"type": "object"},
    "object": {"type": "object"},
    "any": {},
    "callable": {"type": "string"},  # these datasets pass functions as source text
}
_JSON_TYPES: dict[str, Callable[[Any], bool]] = {
    "string": lambda value: isinstance(value, str),
    "integer": lambda value: isinstance(value, int) and not isinstance(value, bool),
    "number": lambda value: isinstance(value, int | float) and not isinstance(value, bool),
    "boolean": lambda value: isinstance(value, bool),
    "array": lambda value: isinstance(value, list),
    "object": lambda value: isinstance(value, dict),
    "null": lambda value: value is None,
}


def tool_name(raw: str) -> str:
    """Letters, digits and single underscores. Both parsers and our wire format accept these."""
    name = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9]", "_", raw)).strip("_")
    if not name or len(name) > 64:
        raise malformed("unusable_tool_name")
    return name


def _split_top(text: str) -> list[str]:
    """Split at commas that are not inside brackets or quotes."""
    parts, depth, quote, start = [], 0, "", 0
    for position, letter in enumerate(text):
        if quote:
            quote = "" if letter == quote else quote
        elif letter in "'\"":
            quote = letter
        elif letter in "[(":
            depth += 1
        elif letter in "])":
            depth -= 1
        elif letter == "," and depth == 0:
            parts.append(text[start:position].strip())
            start = position + 1
    return [*parts, text[start:].strip()]


def python_type(text: str) -> dict[str, Any]:
    """`List[Union[int, float]]` as JSON Schema."""
    match = re.fullmatch(r"\s*(?:typing\.)?(\w+)\s*(?:\[(.*)\])?\s*", text, re.S)
    if match is None:
        raise malformed("unknown_parameter_type")
    name, inner = match[1].lower(), match[2]
    if name == "optional" and inner:
        return python_type(inner)
    if name == "union" and inner:
        options = [python_type(part) for part in _split_top(inner)]
        kinds = {option.get("type") for option in options}
        return {"type": "number"} if kinds == {"integer", "number"} else {"anyOf": options}
    if name not in _PYTHON_TYPES:
        raise malformed("unknown_parameter_type")
    schema = dict(_PYTHON_TYPES[name])
    if inner and name in ("list", "set", "array"):
        schema["items"] = python_type(inner)
    if inner and name == "tuple":
        members = [python_type(part) for part in _split_top(inner) if part != "..."]
        if members and all(member == members[0] for member in members):
            schema["items"] = members[0]
    return schema


def parameter(raw: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """One parameter written in Python notation, and whether it may be left out."""
    declared, *notes = _split_top(str(raw.get("type", "any")))
    schema = python_type(declared)
    optional = any(note.lower().startswith(("optional", "default")) for note in notes)
    if raw.get("description"):
        schema["description"] = str(raw["description"])
    default = raw.get("default")
    kind = schema.get("type")
    if default not in (None, "") and isinstance(kind, str):
        # Defaults are often strings, whatever the type. An unreadable one is left out.
        if isinstance(default, str) and kind != "string":
            try:
                default = json.loads(default)
            except ValueError:
                default = None
        if default is not None and _JSON_TYPES[kind](default):
            schema["default"] = default
    return schema, optional


def argument_problem(arguments: dict[str, Any], parameters: dict[str, Any]) -> str | None:
    """The first way in which a call breaks its declaration."""
    properties = parameters.get("properties") or {}
    if set(arguments) - set(properties) and parameters.get("additionalProperties") is not True:
        return "unknown_argument"
    if set(parameters.get("required") or ()) - set(arguments):
        return "missing_argument"
    for name, value in arguments.items():
        kinds = (properties.get(name) or {}).get("type")
        kinds = [kinds] if isinstance(kinds, str) else kinds or []
        known = [_JSON_TYPES[kind] for kind in kinds if kind in _JSON_TYPES]
        if known and not any(test(value) for test in known):
            return "wrong_argument_type"
    return None


def as_object(value: Any, reason: str) -> dict[str, Any]:
    """A JSON object that may be stored as text."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise malformed(reason) from None
    if not isinstance(value, dict):
        raise malformed(reason)
    try:
        canonical_json(value).encode("utf-8")
    except (ValueError, TypeError, RecursionError):
        raise malformed(reason) from None
    return value


def unique_tools(tools: list[ImportedTool]) -> list[ImportedTool]:
    if len({tool.name for tool in tools}) != len(tools):
        raise malformed("ambiguous_tool_name")
    return tools


def make_calls(step: int, pairs: list[tuple[str, dict[str, Any]]]) -> list[ToolCall]:
    """Our own IDs, in the form that `temper_engine.wire` accepts."""
    return [
        ToolCall(id=f"call_{step}_{index}", name=name, arguments=arguments)
        for index, (name, arguments) in enumerate(pairs)
    ]


def check_calls(calls: list[ToolCall], tools: list[ImportedTool]) -> None:
    declared = {tool.name: tool.parameters for tool in tools}
    for call in calls:
        if call.name not in declared:
            raise malformed("undeclared_tool")
        if problem := argument_problem(call.arguments, declared[call.name]):
            raise malformed(problem)


_REFUSES = re.compile(
    r"\b(?:unable|can(?:not|'t| not)|(?:don't|do not) have|not able|not equipped|beyond my)\b", re.I
)
_ASKS = re.compile(
    r"\?|\bplease (?:provide|specify|share|tell|clarify|confirm)\b|\bI(?:'ll| will|'d)? need\b",
    re.I,
)


def behavior_of(message: Message) -> Behavior:
    """Read from the reply itself, because the sources do not label it.

    A refusal is not a direct answer: nearly every When2Call reply that asks nothing refuses.
    """
    if message.tool_calls:
        return "call"
    text = (message.content or "").replace("\u2019", "'")
    opening = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
    if _REFUSES.search(opening) and "?" not in text:
        return "refuse"
    return "clarify" if _ASKS.search(text) else "direct"


# The held-out domain

_REVIEW = re.compile(
    r"\b(?:pull|merge)[\s_-]*requests?\b|\bPR\s*#?\d+|\bcode[\s_-]*reviews?\b", re.I
)


def resembles_heldout(example: Example) -> bool:
    """Pull request review in any form, in the request or in the tools on offer."""
    texts = [m.content or "" for branch in example.branches for m in branch if m.role == "user"]
    texts += [tool.name.replace("_", " ") for tool in example.tools]
    texts += [call.name for branch in example.branches for m in branch for call in m.tool_calls]
    return any(_REVIEW.search(text) for text in texts)


def screen(example: Example, evaluation: EvaluationIndex) -> None:
    """Raise if a row touches evaluation text or the held-out domain."""
    if resembles_heldout(example):
        raise Rejection("overlap", "heldout_domain")
    for branch in example.branches:
        if hits := evaluation.hits(branch):
            raise Rejection("overlap", f"{hits[0].kind}:{hits[0].source}")


# Selection


@dataclass
class Report:
    """Where every raw row of one pool went."""

    pool: str
    raw: int = 0
    reasons: Counter[str] = field(default_factory=Counter)
    selected: int = 0
    eligible: int = 0
    facts: dict[str, Any] = field(default_factory=dict)
    repeats: list[dict[str, Any]] = field(default_factory=list)  # which row won, and how

    def refuse(self, rejection: Rejection) -> None:
        self.reasons[f"{rejection.stage}:{rejection.reason}"] += 1

    def stages(self) -> dict[str, int]:
        found = dict.fromkeys(STAGES, 0)
        for reason, count in self.reasons.items():
            found[reason.split(":")[0]] += count
        found["selected"] = self.selected
        return found

    def check(self) -> None:
        if sum(self.stages().values()) != self.raw:
            raise RuntimeError(f"{self.pool}: {self.stages()} does not add up to {self.raw} rows")

    def document(self) -> dict[str, Any]:
        self.check()
        return {
            "raw": self.raw,
            "stages": self.stages(),
            "eligible_after_all_checks": self.eligible,
            "reasons": dict(sorted(self.reasons.items())),
            **self.facts,
        }


def request_text(example: Example) -> str:
    messages = example.messages if isinstance(example, ImportEnvelope) else example.prompt
    return "\n".join(m.content or "" for m in messages if m.role == "user")


def deduplicate(
    examples: Iterable[Example], report: Report, seed: int, index: DuplicateIndex | None = None
) -> list[Example]:
    """The first row with a request and its calls stays."""
    index = index or DuplicateIndex(seed)
    kept = []
    for example in examples:
        text = request_text(example)
        calls = calls_hash([m for branch in example.branches for m in branch])
        if match := index.find(text, calls):
            report.reasons["duplicate:similar_request_and_same_calls"] += 1
            report.repeats.append(
                {
                    "removed": example.example_id,
                    "winner": match.winner,
                    "method": match.method,
                    "similarity": match.similarity,
                    "text_sha256": stable_hash(text),
                    "calls_sha256": calls,
                }
            )
            continue
        index.add(example.example_id, text, calls)
        kept.append(example)
    return kept


def sample(examples: list[Example], cap: int, seed: int, report: Report) -> list[Example]:
    """A fixed random order that does not depend on how many rows are taken."""
    ordered = sorted(examples, key=lambda e: stable_hash([seed, report.pool, e.example_id]))
    report.eligible = len(ordered)
    report.selected = min(cap, len(ordered))
    if len(ordered) > cap:
        report.reasons["surplus:over_the_cap"] += len(ordered) - cap
    report.check()
    return ordered[:cap]


def collect(
    rows: Iterable[Any],
    convert: Callable[[Any], Example],
    evaluation: EvaluationIndex,
    report: Report,
) -> list[Example]:
    """Convert and screen rows, counting every refusal."""
    found = []
    for row in rows:
        report.raw += 1
        try:
            example = convert(row)
            screen(example, evaluation)
        except Rejection as rejection:
            report.refuse(rejection)
        else:
            found.append(example)
    return found
