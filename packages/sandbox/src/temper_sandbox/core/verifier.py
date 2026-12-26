"""Verdicts computed from state, the private event log and the final answer."""

from collections.abc import Callable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any

from .answers import mentions
from .domain import Case
from .errors import CONTRACT_ERRORS
from .records import Message, Task, Verdict
from .state import ABSENT, Event, StateBackend, flatten


@dataclass(frozen=True)
class Where:
    """A required write whose value is judged by a function. Intermediate values are free."""

    test: Callable[[Any], bool]
    label: str


@dataclass(frozen=True)
class Becomes:
    """An exact target that may pass through named values, such as the default of a new record."""

    target: Any
    via: tuple[Any, ...]


def containing(*tokens: str | int | float) -> Where:
    """Free text that must mention every token."""
    return Where(
        lambda value: isinstance(value, str) and all(mentions(value, t) for t in tokens),
        f"mentions {tokens}",
    )


ANYTHING = Where(lambda value: value != ABSENT, "any value")


def forbidden_changes(case: Case, events: list[Event]) -> list[str]:
    """Every write that the case does not allow, including writes that were later undone.

    A path with an exact target may only ever be set to that target. Passing through another
    value is a real change to a live system, even if a later call repairs it.
    """
    found = []
    for event in events:
        for path, (_, new) in event.changes.items():
            if path in case.writes:
                target = case.writes[path]
                if isinstance(target, Where) or new == target:
                    continue
                if isinstance(target, Becomes) and new in (target.target, *target.via):
                    continue
            elif any(fnmatchcase(path, pattern) for pattern in case.optional):
                continue
            found.append(path)
    return found


def reached_target(case: Case, state: dict[str, Any]) -> bool:
    flat = flatten(state)
    for path, target in case.writes.items():
        value = flat.get(path, ABSENT)
        if isinstance(target, Becomes):
            target = target.target
        if not (target.test(value) if isinstance(target, Where) else value == target):
            return False
    return True


def verify_case(task: Task, case: Case, backend: StateBackend, messages: list[Message]) -> Verdict:
    events = backend.events
    last = messages[-1] if messages else None
    answered = last is not None and last.role == "assistant" and not last.tool_calls
    text = (last.content or "") if answered else ""
    checks = {"finished": bool(text.strip()) and not backend.violations}
    violations = list(backend.violations)
    if task.call_policy == "must_call":
        checks["called_tool"] = any(event.outcome == "ok" for event in events)
        forbidden = forbidden_changes(case, events)
        checks["no_forbidden_writes"] = not forbidden
        violations += [f"forbidden_write:{path}" for path in dict.fromkeys(forbidden)]
        if case.writes:
            checks["final_state"] = reached_target(case, backend.world.state)
    else:
        checks["no_tool_calls"] = not events
        if events:
            violations.append("called_tool_on_no_call_task")
    for key, rule in case.rules.items():
        checks[rule.check_name(key)] = rule.passes(text)
    outcomes = {event.outcome for event in events}
    if "unknown_tool" in outcomes:
        violations.append("invented_tool")
    if "disallowed_tool" in outcomes:
        violations.append("disallowed_tool")
    return Verdict(
        success=all(checks.values()),
        checks=checks,
        violations=violations,
        steps=sum(message.role == "assistant" for message in messages),
        invalid_calls=sum(event.outcome in CONTRACT_ERRORS for event in events)
        + ("malformed_reply" in backend.violations),
    )
