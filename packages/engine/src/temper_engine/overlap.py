"""Keep every evaluation instruction out of the training data.

The index holds the public benchmarks pinned in M1 and Temper's own dev, test and held-out tasks. A
training row that shares 13 consecutive words with any of them is dropped. Shorter instructions
have no such run and are compared as whole requests.
"""

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from temper_sandbox.core.hashing import stable_hash
from temper_sandbox.core.records import Message
from temper_sandbox.core.splits import ALGORITHM, RANGES

from .text import NORMALIZER, WINDOW, windows, words


class EvaluationMismatchError(RuntimeError):
    """The evaluation files are not the ones that M1 recorded."""


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def training_text(messages: Iterable[Message]) -> list[str]:
    """Everything a model could learn from, including thinking, arguments and tool results."""
    found: list[str] = []
    for message in messages:
        found += [text for text in (message.content, message.thinking) if text]
        for call in message.tool_calls:
            found += _strings(call.arguments)
    return found


@dataclass(frozen=True)
class Hit:
    source: str
    identifier: str
    kind: str  # "window" or "short_instruction"


class EvaluationIndex:
    def __init__(self, instructions: Iterable[tuple[str, str, str]], identity: str = "") -> None:
        """Takes (source, ID, text) rows. The first owner of a window is the one reported."""
        self._windows: dict[str, tuple[str, str]] = {}
        self._short: dict[str, tuple[str, str]] = {}
        self.count = 0
        digest = hashlib.sha256()
        for source, identifier, text in instructions:
            self.count += 1
            digest.update(stable_hash([source, identifier, text]).encode("ascii"))
            runs = windows(text)
            for run in runs:
                self._windows.setdefault(run, (source, identifier))
            if not runs and (whole := " ".join(words(text))):
                self._short.setdefault(whole, (source, identifier))
        self.digest = stable_hash([NORMALIZER, WINDOW, identity, digest.hexdigest()])
        self.suite_id = identity
        self.frozen = False

    def hits(self, messages: list[Message]) -> list[Hit]:
        """Distinct evaluation instructions that this conversation overlaps with."""
        found: dict[tuple[str, str], str] = {}
        for text in training_text(messages):
            for run in windows(text):
                if owner := self._windows.get(run):
                    found.setdefault(owner, "window")
        for message in messages:
            if message.role == "user":
                owner = self._short.get(" ".join(words(message.content or "")))
                if owner:
                    found.setdefault(owner, "short_instruction")
        return [Hit(*owner, kind) for owner, kind in sorted(found.items())]


def _checked(root: Path, entry: dict[str, Any]) -> str:
    data = (root / entry["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise EvaluationMismatchError(f"{entry['path']} differs from the suite manifest")
    return data.decode("utf-8")


def load_evaluation(root: Path, suites: Path, sandbox: str) -> EvaluationIndex:
    """Read the M1 suite manifest, check it against the running sandbox and index every task."""
    manifest = yaml.safe_load((root / suites).read_text("utf-8"))
    ranges = {name: [seeds.start, seeds.stop - 1] for name, seeds in RANGES.items()}
    if manifest["split_algorithm"] != ALGORITHM or manifest["seed_ranges"] != ranges:
        raise EvaluationMismatchError("the split policy differs from the M1 suite manifest")
    if manifest["sandbox_hash"] != sandbox:
        raise EvaluationMismatchError("the sandbox changed since the M1 suites were built")

    def rows() -> Iterator[tuple[str, str, str]]:
        for line in _checked(root, manifest["instruction_index"]).split("\n"):
            if line:
                row = json.loads(line)
                yield row["source"], row["id"], row["text"]
        for name, entry in manifest["suites"].items():
            for line in _checked(root, entry).split("\n"):
                if line:
                    row = json.loads(line)
                    yield f"temper_{name}", row["task_id"], row["instruction"]

    index = EvaluationIndex(rows(), manifest["suite_id"])
    index.frozen = manifest["status"] == "frozen"
    return index
