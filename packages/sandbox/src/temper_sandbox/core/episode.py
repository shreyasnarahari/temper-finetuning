"""Run one policy on one task, and replay what it did."""

from dataclasses import dataclass
from typing import Any

from .domain import SandboxDomain
from .errors import MalformedReplyError, PolicyTransportError
from .hashing import stable_hash
from .identity import sandbox_hash
from .records import (
    Message,
    Policy,
    Source,
    Task,
    Termination,
    ToolCall,
    Trajectory,
    validate_transcript,
)
from .state import StateBackend
from .storage import AttemptEnvelope


def trajectory_id(task_id: str, model_id: str, sample_index: int, namespace: str = "") -> str:
    """Stable across retries. Use a namespace to keep an experiment apart from the main runs."""
    return stable_hash([namespace, task_id, model_id, sample_index])


def _normalize(reply: Message, step: int) -> Message:
    """Assign our own call IDs, so a model cannot choose or repeat them."""
    calls = [
        ToolCall(id=f"call_{step}_{index}", name=item.name, arguments=item.arguments)
        for index, item in enumerate(reply.tool_calls)
    ]
    return Message(
        role="assistant", content=reply.content, tool_calls=calls, thinking=reply.thinking
    )


async def run_attempt(
    task: Task,
    domain: SandboxDomain,
    policy: Policy,
    *,
    model_id: str = "scripted",
    sample_index: int = 0,
    source: Source = "policy",
    license: str = "unlicensed-internal",
    engine_version: str = "sandbox",
    namespace: str = "",
) -> AttemptEnvelope:
    """Play the task to its end. Calls in one turn run in the order they were written."""
    backend = domain.make_backend(task.seed)
    backend.expose(task.tool_names)
    initial = backend.digest()
    specs = [spec for spec in domain.tools() if spec.name in set(task.tool_names)]
    messages = [
        Message(role="system", content=domain.system_prompt),
        Message(role="user", content=task.instruction),
    ]
    parse_errors: list[str] = []
    termination: Termination = "step_cap"

    def raw_turns() -> list[str]:
        return list(getattr(policy, "raw_turns", []))

    for step in range(1, task.max_steps + 1):
        backend.turn = step
        try:
            reply = await policy.act(
                [message.model_copy(deep=True) for message in messages],
                [spec.model_copy(deep=True) for spec in specs],
            )
        except PolicyTransportError as error:
            return AttemptEnvelope(
                status="incomplete",
                task=task,
                model_id=model_id,
                sample_index=sample_index,
                initial_snapshot_hash=initial,
                raw_turns=raw_turns(),
                failure=f"{type(error).__name__}: {error}",
            )
        except MalformedReplyError as error:
            messages.append(Message(role="assistant", content=error.raw))
            backend.violations.append("malformed_reply")
            parse_errors.append(error.reason)
            termination = "malformed_reply"
            break
        if not isinstance(reply, Message) or reply.role != "assistant":
            # A policy may only speak as the assistant. It cannot supply tool results.
            backend.violations.append("forged_message")
            parse_errors.append(f"policy returned a {getattr(reply, 'role', type(reply))} message")
            termination = "forged_message"
            break
        reply = _normalize(reply, step)
        messages.append(reply)
        if not reply.tool_calls:
            termination = "final_answer"
            break
        for request in reply.tool_calls:
            output = domain.execute(backend, request)
            messages.append(
                Message(role="tool", content=output, tool_call_id=request.id, name=request.name)
            )
    tokens_in, tokens_out = getattr(policy, "usage", (0, 0))
    trajectory = Trajectory(
        traj_id=trajectory_id(task.task_id, model_id, sample_index, namespace),
        task=task,
        messages=messages,
        verdict=domain.verify(task, backend, messages),
        model_id=model_id,
        source=source,
        license=license,
        sandbox_hash=sandbox_hash(),
        engine_version=engine_version,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
    )
    return AttemptEnvelope(
        status="scored",
        task=task,
        model_id=model_id,
        sample_index=sample_index,
        termination=termination,
        trajectory=trajectory,
        initial_snapshot_hash=initial,
        final_snapshot_hash=backend.digest(),
        raw_turns=raw_turns(),
        parse_errors=parse_errors,
    )


async def run_episode(task: Task, domain: SandboxDomain, policy: Policy) -> Trajectory:
    """The source interface. Raises when the endpoint failed and nothing can be scored."""
    envelope = await run_attempt(task, domain, policy)
    if envelope.trajectory is None:
        raise PolicyTransportError(envelope.failure)
    return envelope.trajectory


@dataclass(frozen=True)
class Replay:
    backend: StateBackend
    differences: list[str]

    @property
    def matches(self) -> bool:
        return not self.differences


def replay(envelope: AttemptEnvelope, domain: SandboxDomain) -> Replay:
    """Execute the recorded calls on a fresh backend and compare everything that was stored."""
    trajectory = envelope.trajectory
    if trajectory is None:
        raise ValueError("an incomplete attempt cannot be replayed")
    task, messages = trajectory.task, trajectory.messages
    differences: list[str] = []

    def compare(label: str, recorded: Any, actual: Any) -> None:
        if recorded != actual:
            differences.append(f"{label}: recorded {recorded!r}, replayed {actual!r}")

    validate_transcript(messages)
    compare("task", task, domain.task(task.template, task.seed, task.split))
    backend = domain.make_backend(task.seed)
    backend.expose(task.tool_names)
    compare("initial snapshot", envelope.initial_snapshot_hash, backend.digest())
    if envelope.termination in ("malformed_reply", "forged_message"):
        backend.violations.append(envelope.termination)
    recorded = {m.tool_call_id: m.content for m in messages if m.role == "tool"}
    for message in messages:
        if message.role != "assistant":
            continue
        backend.turn += 1
        for request in message.tool_calls:
            compare(request.id, recorded.get(request.id), domain.execute(backend, request))
    compare("final snapshot", envelope.final_snapshot_hash, backend.digest())
    compare("verdict", trajectory.verdict, domain.verify(task, backend, messages))
    return Replay(backend, differences)
