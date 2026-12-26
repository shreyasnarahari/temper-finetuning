"""Which generators may contribute training text."""

import re
from collections.abc import Iterable

PROHIBITED = re.compile(r"qwen|qwq", re.I)


def prohibited(generators: Iterable[str]) -> list[str]:
    return sorted({name for name in generators if PROHIBITED.search(name)})
