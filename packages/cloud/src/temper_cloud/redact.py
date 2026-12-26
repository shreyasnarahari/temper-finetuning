"""Remove credentials from anything that may be printed, logged or stored."""

import re
from collections.abc import Iterable, Mapping
from typing import Any

from .spec import SECRET_VALUE

MASK = "[redacted]"
_HEADER = re.compile(r"(?i)\b(authorization|proxy-authorization|modal-secret|modal-key)(\W+)(\S.*)")
_BEARER = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=:-]+")
_SIGNED = re.compile(r"(?i)([?&](?:x-amz-[a-z-]+|signature|sig|token|key)=)[^&\s\"']+")
_SENSITIVE_KEYS = {"authorization", "proxy-authorization", "cookie", "set-cookie"}


class Redactor:
    """Masks known secret values plus anything shaped like a credential."""

    def __init__(self, values: Iterable[str] = ()) -> None:
        # Longest first, so a value that contains another is masked whole.
        self._values = sorted({v for v in values if len(v) >= 4}, key=len, reverse=True)

    @classmethod
    def from_environment(cls, environment: Mapping[str, str], names: Iterable[str]) -> "Redactor":
        return cls(environment[name] for name in names if environment.get(name))

    def text(self, value: str) -> str:
        for secret in self._values:
            value = value.replace(secret, MASK)
        value = _BEARER.sub(lambda m: f"{m.group(1)} {MASK}", value)
        value = _HEADER.sub(lambda m: f"{m.group(1)}{m.group(2)}{MASK}", value)
        value = _SIGNED.sub(lambda m: f"{m.group(1)}{MASK}", value)
        return SECRET_VALUE.sub(MASK, value)

    def data(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, Mapping):
            return {
                key: MASK if str(key).lower() in _SENSITIVE_KEYS else self.data(item)
                for key, item in value.items()
            }
        if isinstance(value, list | tuple):
            return [self.data(item) for item in value]
        return value
