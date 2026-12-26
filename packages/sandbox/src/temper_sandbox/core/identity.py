"""A digest of everything that can change a task, a tool result or a verdict."""

import ast
import hashlib
from functools import lru_cache
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
SCORED = ("core", "domains")


def _meaning(path: Path) -> bytes:
    """Comments and formatting do not count. Docstrings do, because tools publish them."""
    if path.suffix == ".py":
        return ast.dump(ast.parse(path.read_text("utf-8"))).encode("utf-8")
    return path.read_bytes()


@lru_cache(maxsize=1)
def sandbox_hash() -> str:
    """Covers core and domain code plus world fixtures. Golden recordings are not included."""
    digest = hashlib.sha256()
    files = [p for folder in SCORED for p in (PACKAGE / folder).rglob("*")]
    for path in sorted(files, key=lambda p: p.relative_to(PACKAGE).as_posix()):
        if path.suffix in (".py", ".json"):
            digest.update(path.relative_to(PACKAGE).as_posix().encode("utf-8"))
            digest.update(hashlib.sha256(_meaning(path)).digest())
    return digest.hexdigest()
