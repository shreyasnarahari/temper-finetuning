"""Static rules from AGENTS.md, written as functions so each can be shown to fail."""

import ast
import re
from collections.abc import Iterator
from pathlib import Path

MEMBERS = {
    "temper_sandbox": set(),
    "temper_engine": {"temper_sandbox"},
    "temper_train": {"temper_sandbox", "temper_engine"},
    "temper_eval": {"temper_sandbox", "temper_engine"},
    "temper_cloud": set(),
}
PROVIDER_MODULES = {"modal", "runpod"}
PROVIDER_HOSTS = re.compile(
    r"(?:api|rest)\.runpod\.(?:io|ai)|proxy\.runpod\.net|modal\.(?:run|com)"
)
EXCLUDED_MODEL = re.compile(r"qwen", re.I)


def imported_modules(source: str) -> Iterator[str]:
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module.split(".")[0]


def member_violations(package: str, source: str) -> list[str]:
    """Imports of workspace members that this package may not use."""
    allowed = MEMBERS[package] | {package}
    return sorted({m for m in imported_modules(source) if m in MEMBERS and m not in allowed})


def provider_violations(source: str) -> list[str]:
    """Provider SDK imports and API hostnames, forbidden outside packages/cloud."""
    found = {m for m in imported_modules(source) if m in PROVIDER_MODULES}
    return sorted(found | set(PROVIDER_HOSTS.findall(source)))


def excluded_models(text: str) -> list[str]:
    return EXCLUDED_MODEL.findall(text)


def python_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*.py") if "__pycache__" not in p.parts)
