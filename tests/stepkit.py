"""Prompts and raw completions for the reward tests, in Gemma's own syntax."""

import json

from policykit import Script
from temper_engine.derived import PromptRow
from temper_engine.wire import wire_name
from temper_sandbox.core.episode import run_attempt
from temper_sandbox.core.identity import sandbox_hash
from temper_sandbox.domains import load_domain


def call_of(domain, tool, /, **args):
    """A call as Gemma writes it."""

    def write(value):
        if isinstance(value, str):
            return f'<|"|>{value}<|"|>'
        if isinstance(value, dict):
            return "{" + ",".join(f"{k}:{write(v)}" for k, v in value.items()) + "}"
        return json.dumps(value)

    return f"<|tool_call>call:{wire_name(f'{domain}.{tool}')}{write(args)}<tool_call|>"


def written(domain, turn):
    """A golden turn as raw model output, with the token that ends it."""
    if isinstance(turn, str):
        return f"{turn}<turn|>"
    return "".join(call_of(domain, c.tool, **c.args) for c in turn) + "<|tool_response>"


async def _attempt(task, domain, turns):
    return await run_attempt(task, domain, Script(domain, turns), source="teacher")


def prompt_after(name, turns=(), seed=11, kind="call"):
    """The prompt that follows these turns, which need not be good ones."""
    import asyncio

    domain_name, template = name.split("/")
    domain = load_domain(domain_name)
    task = domain.task(template, seed, "train")
    envelope = asyncio.run(_attempt(task, domain, [*turns, "stop"]))
    messages = envelope.trajectory.messages[:-1]
    backend = domain.make_backend(seed)
    backend.expose(task.tool_names)
    for message in messages:
        for request in message.tool_calls:
            domain.execute(backend, request)
    return PromptRow(
        prompt_id="p",
        traj_id="t",
        source=envelope.trajectory.source,
        license="x",
        task=task,
        kind=kind,
        decision_index=len(turns),
        prefix=messages,
        state_sha256=backend.digest(),
        sandbox_hash=sandbox_hash(),
        tokens=1,
    )


def golden(name, seed=11):
    domain, template = name.split("/")
    return load_domain(domain).compiled(template, seed)
