"""Seeded randomness derived from explicit labels."""

import hashlib
from random import Random


def derive_seed(seed: int, *labels: str) -> int:
    """Mix a seed with labels so that independent streams never share state."""
    payload = "\x1f".join([str(seed), *labels]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def make_rng(seed: int, *labels: str) -> Random:
    return Random(derive_seed(seed, *labels))
