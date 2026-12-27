"""Find rows that repeat an earlier row.

A row is a duplicate when its instruction is nearly the same as an earlier one and it makes exactly
the same calls. Neither half is enough. Templates repeat their wording on purpose, so two tasks that
differ only in their target would be lost, and all direct answers share the empty call sequence.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from temper_sandbox.core.hashing import stable_hash
from temper_sandbox.core.records import Message

from .text import NORMALIZER, SHINGLE, jaccard, shingles, tokens

if TYPE_CHECKING:
    from datasketch import MinHash

THRESHOLD = 0.85
PERMUTATIONS = 128
# The approximate search only proposes candidates. Its own threshold is lower, so that a pair just
# above 0.85 is not missed, and the exact value decides.
SEARCH_THRESHOLD = 0.6
NO_CALLS = stable_hash([])


def calls_hash(messages: list[Message]) -> str:
    """The ordered calls with sorted argument keys. Call IDs are left out."""
    return stable_hash([[c.name, c.arguments] for m in messages for c in m.tool_calls])


@dataclass(frozen=True)
class Match:
    winner: str
    method: str
    similarity: float


class DuplicateIndex:
    """Compares new rows with every row added before them. The first row always wins."""

    def __init__(self, seed: int, threshold: float = THRESHOLD, size: int = SHINGLE) -> None:
        # Imported here because the training image reads dataset rows but never compares them.
        from datasketch import MinHash, MinHashLSH

        self.threshold = threshold
        self.size = size
        self._sketcher = MinHash
        self._seed = seed
        self._search = MinHashLSH(threshold=SEARCH_THRESHOLD, num_perm=PERMUTATIONS)
        self._rows: dict[str, tuple[int, frozenset[str], str]] = {}
        self._exact: dict[tuple[str, str], str] = {}
        self._by_calls: defaultdict[str, list[str]] = defaultdict(list)

    def __len__(self) -> int:
        return len(self._rows)

    def describe(self) -> dict[str, Any]:
        return {
            "normalizer": NORMALIZER,
            "shingle_words": self.size,
            "threshold": self.threshold,
            "permutations": PERMUTATIONS,
            "search_threshold": SEARCH_THRESHOLD,
            "rule": "similar instruction and identical calls",
        }

    def _sketch(self, parts: frozenset[str]) -> "MinHash":
        sketch = self._sketcher(num_perm=PERMUTATIONS, seed=self._seed)
        sketch.update_batch([part.encode("utf-8") for part in sorted(parts)])
        return sketch

    def find(self, instruction: str, calls: str) -> Match | None:
        same = self._exact.get((" ".join(tokens(instruction)), calls))
        if same is not None:
            return Match(same, "exact_text", 1.0)
        parts = shingles(instruction, self.size)
        found = []
        for name in self._search.query(self._sketch(parts)):
            order, other, other_calls = self._rows[name]
            if other_calls == calls and (score := jaccard(parts, other)) >= self.threshold:
                found.append((order, name, score))
        if not found:
            return None
        _, name, score = min(found)
        return Match(name, "similar_text", round(score, 4))

    def add(self, name: str, instruction: str, calls: str) -> None:
        if name in self._rows:
            raise ValueError(f"{name} is already indexed")
        parts = shingles(instruction, self.size)
        self._rows[name] = (len(self._rows), parts, calls)
        self._search.insert(name, self._sketch(parts))
        self._exact.setdefault((" ".join(tokens(instruction)), calls), name)
        self._by_calls[calls].append(name)

    def same_calls(self, calls: str) -> list[str]:
        """Rows with identical calls but another instruction. Recorded for review, never dropped."""
        return [] if calls == NO_CALLS else list(self._by_calls.get(calls, []))
