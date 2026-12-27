"""Score one assistant turn after a replayed prefix. Every part is computed by code and logged.

A turn of calls is judged by its progress, a turn of text by the full episode verifier. Nothing is
appended to rescue a turn, and nothing the turn claims about results is believed.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from temper_engine.derived import PromptRow
from temper_engine.parsers import Family, parse_reply
from temper_sandbox.core.domain import SandboxDomain
from temper_sandbox.core.errors import CONTRACT_ERRORS, MalformedReplyError
from temper_sandbox.core.identity import sandbox_hash
from temper_sandbox.core.records import Message, ToolCall
from temper_sandbox.core.state import StateBackend
from temper_sandbox.domains import load_domain

from .config import RewardSpec
from .progress import ORACLE_VERSION, Evidence, Executed, execute, oracle_for

PARTS = ("success", "format", "arguments", "extra_steps", "restraint")
# Tokens that only the server or the template may write. One of them at the very end is how a turn
# stops. Anywhere else the model is writing somebody else's part.
_ENDINGS = {
    "gemma4": ("<turn|>", "<|tool_response>", "<eos>"),
    "ministral3": ("</s>",),
}
_FOREIGN = {
    "gemma4": ("<|turn>", "<turn|>", "<|tool_response>", "<tool_response|>", "<|tool>", "<tool|>"),
    "ministral3": ("[INST]", "[/INST]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[SYSTEM_PROMPT]"),
}
_CALL_MARKS = {"gemma4": ("<|tool_call>", "<tool_call|>"), "ministral3": ("[TOOL_CALLS]",)}


class PromptReplayError(RuntimeError):
    """The stored prefix is not what this sandbox produces. The data is wrong, not the model."""


@dataclass(frozen=True)
class Replayed:
    domain: SandboxDomain
    backend: StateBackend
    evidence: Evidence


def replay_prefix(row: PromptRow) -> Replayed:
    """A fresh backend right before the turn, with every stored result checked on the way."""
    if row.sandbox_hash != sandbox_hash():
        raise PromptReplayError(f"{row.prompt_id} was built with another sandbox version")
    task = row.task
    domain = load_domain(task.domain)
    if domain.task(task.template, task.seed, task.split) != task:
        raise PromptReplayError(f"{row.prompt_id}: the task changed")
    backend = domain.make_backend(task.seed)
    backend.expose(task.tool_names)
    evidence = Evidence()
    stored = {m.tool_call_id: m.content for m in row.prefix if m.role == "tool"}
    for message in row.prefix:
        if message.role != "assistant":
            continue
        backend.turn += 1
        for call in message.tool_calls:
            done = execute(domain, backend, call)
            if stored.get(call.id) != done.output:
                raise PromptReplayError(f"{row.prompt_id}: {call.id} gave another result")
            evidence.add(done)
    if backend.digest() != row.state_sha256:
        raise PromptReplayError(f"{row.prompt_id}: the state before the turn differs")
    return Replayed(domain, backend, evidence)


@dataclass(frozen=True)
class StepScore:
    parts: dict[str, float]
    flags: dict[str, bool]
    calls: int
    steps: int  # assistant turns through this one
    codes: tuple[str, ...]

    @property
    def total(self) -> float:
        return round(sum(self.parts[name] for name in PARTS), 6)

    @property
    def success(self) -> bool:
        return self.flags["success"]

    def as_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "parts": self.parts,
            "flags": self.flags,
            "calls": self.calls,
            "steps": self.steps,
            "codes": list(self.codes),
        }


def _read(family: Family, text: str, truncated: bool) -> tuple[Message | None, str | None]:
    """The turn as a message, or why it is none."""
    body = text.rstrip()
    for ending in _ENDINGS[family]:
        body = body.removesuffix(ending).rstrip()
    if truncated:
        return None, "truncated"
    if any(token in body for token in _FOREIGN[family]):
        return None, "forged_turn"
    try:
        reply = parse_reply(family, text)
    except MalformedReplyError:
        return None, "malformed_reply"
    if not reply.tool_calls and not (reply.content or "").strip():
        return None, "empty_reply"
    return reply, None


def score_turn(
    row: PromptRow, text: str, *, family: Family, spec: RewardSpec, truncated: bool = False
) -> StepScore:
    """Rebuild the state, execute the turn's own calls and judge what they did."""
    now = replay_prefix(row)
    task, backend = row.task, now.backend
    step = row.decision_index + 1
    backend.turn = step
    reply, problem = _read(family, text, truncated)
    calls = reply.tool_calls if reply else []
    attempted = bool(calls) or (
        problem is not None and any(mark in text for mark in _CALL_MARKS[family])
    )
    codes = [problem] if problem else []
    success = valid = False
    if calls:
        success, valid, found = _judge_calls(row, now, calls, step)
        codes += found
    elif reply is not None:
        answer = Message(role="assistant", content=reply.content)
        verdict = now.domain.verify(task, backend, [*row.prefix, answer])
        success = verdict.success
        codes += [f"failed:{name}" for name, passed in verdict.checks.items() if not passed]
        codes += verdict.violations
    quiet = task.call_policy != "must_call"
    if quiet and attempted:
        codes.append(f"called_on_{task.call_policy}")
    weight = {"no_call": spec.no_call, "clarify": spec.clarify}.get(task.call_policy, 0.0)
    parts = {
        "success": spec.success * success,
        "format": spec.format * bool(calls),
        "arguments": spec.arguments * valid,
        "extra_steps": spec.extra_step * max(0, step - task.optimal_steps),
        "restraint": weight * attempted,
    }
    if truncated:
        parts = dict.fromkeys(PARTS, 0.0)
    flags = {
        "success": success,
        "call_turn": bool(calls),
        "valid_arguments": valid,
        "attempted_call": attempted,
        "no_call_violation": attempted and task.call_policy == "no_call",
        "clarify_violation": attempted and task.call_policy == "clarify",
        "truncated": truncated,
    }
    return StepScore(parts, flags, len(calls), step, tuple(dict.fromkeys(codes)))


def _judge_calls(
    row: PromptRow, now: Replayed, calls: Sequence[ToolCall], step: int
) -> tuple[bool, bool, list[str]]:
    before = now.backend.world.state
    turn: list[Executed] = [
        execute(
            now.domain,
            now.backend,
            # Our own IDs, as in an episode. A model cannot choose or repeat them.
            ToolCall(id=f"call_{step}_{index}", name=call.name, arguments=call.arguments),
        )
        for index, call in enumerate(calls)
    ]
    outcomes = [item.event.outcome for item in turn]
    valid = not any(outcome in CONTRACT_ERRORS for outcome in outcomes)
    codes = [outcome for outcome in outcomes if outcome != "ok"]
    if row.task.call_policy != "must_call":
        return False, valid, codes
    oracle = oracle_for(row.task)
    if oracle is None:
        raise PromptReplayError(f"{row.prompt_id} has no tested predicate")
    judged = oracle.judge(now.evidence, before, turn)
    codes += [name for name, passed in judged.checks.items() if not passed]
    return judged.passed, valid, [*codes, *judged.violations]


def reward_identity(spec: RewardSpec) -> dict[str, Any]:
    """Another predicate or sandbox gives other rewards, so scores must not be mixed."""
    return {
        "spec": spec.model_dump(mode="json"),
        "oracle": ORACLE_VERSION,
        "sandbox": sandbox_hash(),
    }
