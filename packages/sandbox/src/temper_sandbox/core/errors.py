"""Failures a model may cause and recover from, kept apart from failures of our own code."""

from typing import Any

# The call broke the published contract. These count as invalid calls.
CONTRACT_ERRORS = frozenset(
    {
        "unknown_tool",
        "disallowed_tool",
        "unknown_field",
        "missing_argument",
        "invalid_type",
        "invalid_value",
    }
)
# The call was well formed, but the world said no. A stale reference is the usual cause.
WORLD_ERRORS = frozenset({"not_found", "gone", "precondition_failed", "conflict"})


class ToolError(Exception):
    """An error the model sees as compact JSON. Never leaves business state changed."""

    def __init__(self, code: str, **detail: Any) -> None:
        if code not in CONTRACT_ERRORS | WORLD_ERRORS:
            raise ValueError(f"unregistered tool error {code}")
        super().__init__(code)
        self.code = code
        self.detail = detail

    def payload(self) -> dict[str, Any]:
        return {"error": self.code, **self.detail}


class InternalToolError(RuntimeError):
    """A bug in a tool or fixture. Stops the episode and is never scored."""


class UnusableSeedError(InternalToolError):
    """The values drawn for this seed make no fair task. Whoever chooses seeds takes another."""


class PolicyTransportError(RuntimeError):
    """The model endpoint failed. The attempt is incomplete and should be retried."""


class MalformedReplyError(RuntimeError):
    """The model produced text that cannot be represented as a message. Scored as a failure."""

    def __init__(self, raw: str, reason: str) -> None:
        super().__init__(reason)
        self.raw = raw
        self.reason = reason
