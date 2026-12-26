"""Training identity: every setting that changes the next update, and nothing else.

Provider, attempt, image registry and volume names stay out. They are recorded as execution
metadata so that a run can move between providers and still count as the same run.
"""

from collections.abc import Mapping
from typing import Any

from temper_sandbox.core.hashing import stable_hash as digest

__all__ = ["IncompatibleRunError", "differences", "digest", "flatten", "require_compatible"]


class IncompatibleRunError(RuntimeError):
    def __init__(self, differences: dict[str, tuple[Any, Any]]) -> None:
        self.differences = differences
        lines = [
            f"  {key}: checkpoint={a!r} requested={b!r}" for key, (a, b) in differences.items()
        ]
        super().__init__("training identity changed since the checkpoint:\n" + "\n".join(lines))


def flatten(value: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, item in value.items():
        name = f"{prefix}{key}"
        if isinstance(item, Mapping):
            flat.update(flatten(item, f"{name}."))
        else:
            flat[name] = item
    return flat


_MISSING = "<absent>"


def differences(saved: Mapping[str, Any], requested: Mapping[str, Any]) -> dict[str, tuple]:
    left, right = flatten(saved), flatten(requested)
    return {
        key: (left.get(key, _MISSING), right.get(key, _MISSING))
        for key in sorted(left.keys() | right.keys())
        if left.get(key, _MISSING) != right.get(key, _MISSING)
    }


def require_compatible(saved: Mapping[str, Any], requested: Mapping[str, Any]) -> None:
    changed = differences(saved, requested)
    if changed:
        raise IncompatibleRunError(changed)
