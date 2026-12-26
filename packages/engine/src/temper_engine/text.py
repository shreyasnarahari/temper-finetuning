"""Versioned text rules shared by deduplication and the contamination check."""

import re
import unicodedata

NORMALIZER = "temper-text-v1"
WINDOW = 13
SHINGLE = 3

# Entity IDs, paths, versions and decimals stay whole, so "svc-a" and "svc-a-eu" differ.
_TOKEN = re.compile(r"\w+(?:[-./:]\w+)*")
# The contamination check ignores all punctuation. That can only find more overlap, never less.
_WORD = re.compile(r"\w+")


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(_fold(text))


def words(text: str) -> list[str]:
    return _WORD.findall(_fold(text))


def shingles(text: str, size: int = SHINGLE) -> frozenset[str]:
    """Runs of tokens. A text shorter than one run is represented by itself."""
    found = tokens(text)
    if len(found) < size:
        return frozenset([" ".join(found)])
    return frozenset(" ".join(found[i : i + size]) for i in range(len(found) - size + 1))


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    union = len(left | right)
    return len(left & right) / union if union else 1.0


def windows(text: str, size: int = WINDOW) -> set[str]:
    """Every run of 13 words. Empty for a shorter text."""
    found = words(text)
    return {" ".join(found[i : i + size]) for i in range(len(found) - size + 1)}
