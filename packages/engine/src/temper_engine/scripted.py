"""A teacher without a model, for tests and for `configs/engine/fake.yaml`."""

import asyncio
from dataclasses import dataclass, field

from temper_sandbox.core.domain import Turn
from temper_sandbox.core.errors import PolicyTransportError
from temper_sandbox.core.records import Message, Policy, Task, ToolSpec
from temper_sandbox.core.rng import make_rng
from temper_sandbox.core.scripted import ScriptedPolicy
from temper_sandbox.domains import load_domain

from .llm import Observer, RequestLog


class UnreachablePolicy:
    """An endpoint that never answers."""

    async def act(self, messages: list[Message], tools: list[ToolSpec]) -> Message:
        raise PolicyTransportError("scripted outage")


class LoggedPolicy(ScriptedPolicy):
    """Reports one request per turn, so that usage counts work without a server."""

    def watch(self, observe: Observer) -> "LoggedPolicy":
        self._observe = observe
        return self

    async def act(self, messages: list[Message], tools: list[ToolSpec]) -> Message:
        await asyncio.sleep(0)  # let the siblings run, as a real request would
        reply = await super().act(messages, tools)
        self._observe(RequestLog("ok", 0.0, 0.0, 0.0, 100, 10, "stop"))
        return reply


@dataclass
class ScriptedSampler:
    """Mostly golden solutions, with a fixed share of mistakes and outages chosen by the seed.

    `scripts` replaces the turns of single attempts. None there means that the endpoint is down.
    """

    mistakes: float = 0.15
    outages: float = 0.02
    scripts: dict[tuple[str, int], tuple[Turn, ...] | None] = field(default_factory=dict)

    def policy(
        self, task: Task, sample_index: int, temperature: float, seed: int, observe: Observer
    ) -> Policy:
        domain = load_domain(task.domain)
        turns = self._turns(task, sample_index, seed)
        if turns is None:
            return UnreachablePolicy()
        return LoggedPolicy.of(domain, turns).watch(observe)

    def _turns(self, task: Task, sample_index: int, seed: int) -> tuple[Turn, ...] | None:
        if (task.task_id, sample_index) in self.scripts:
            return self.scripts[task.task_id, sample_index]
        rng = make_rng(seed, "scripted")
        compiled = load_domain(task.domain).compiled(task.template, task.seed)
        draw = rng.random()
        if draw < self.outages:
            return None
        if draw < self.outages + self.mistakes:
            return rng.choice(compiled.wrong).turns
        return compiled.golden
