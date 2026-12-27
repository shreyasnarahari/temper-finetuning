"""Scripted attempts of a fake policy at real sandbox tasks, for the M5 and M6 tests."""

import asyncio
import json

import httpx
from temper_engine.importers.base import ImportedPreference, ImportedTool, Lineage
from temper_engine.overlap import EvaluationIndex
from temper_engine.wire import canonical_name
from temper_sandbox.core.errors import MalformedReplyError
from temper_sandbox.core.records import Message, ToolCall, ToolSpec
from temper_sandbox.core.scripted import to_message
from temper_sandbox.domains import load_domain
from temper_train.data.policy_samples import SampleStore, make_schedule, sample
from temper_train.data.render import inference_prompt

PARENT = "mistralai/Ministral-3-14B-Instruct-2512-BF16@" + "e" * 40 + "+sft@" + "a" * 40 + "#bf16"
NOTHING = EvaluationIndex([("test", "1", "an instruction that no task will ever contain verbatim")])


class Malformed(str):
    """Raw text that no parser accepts."""


class CutOff(Malformed):
    """The same, but stopped by the token limit."""


class Script:
    """Plays plans, replies and malformed text in order."""

    def __init__(self, domain, turns):
        self.domain, self.turns, self.raw_turns = domain, list(turns), []

    async def act(self, messages, tools):
        turn = self.turns.pop(0)
        if isinstance(turn, Malformed):
            self.raw_turns.append(str(turn))
            reason = "cut off at the token limit" if isinstance(turn, CutOff) else "invalid call"
            raise MalformedReplyError(str(turn), reason)
        if isinstance(turn, Exception):
            raise turn
        return to_message(self.domain, turn)


def triage(template="create_and_route", seed=11):
    domain = load_domain("triage")
    return domain, domain.task(template, seed, "train"), domain.compiled(template, seed)


def schedule_of(*tasks, **changes):
    settings = {
        "parent": PARENT,
        "family": "ministral3",
        "temperature": 0.8,
        "top_p": 1.0,
        "max_tokens": 1024,
        "attempts": 4,
        "seed": 3407,
        "dataset_sha256": "d" * 64,
    }
    return make_schedule(tasks, **{**settings, **changes})


def fill(path, scripts, retries=3, order=None, rounds=1):
    """Sample `scripts[task][slot]`. A list of scripts in one slot is used one per round."""
    tasks = [task for task, _ in scripts.values()]
    store = SampleStore(path, schedule_of(*tasks), retries)
    for number in range(rounds):

        def policy(slot, seed, observe, number=number):
            task, slots = scripts[slot.task_id]
            turns = slots[slot.number]
            if isinstance(turns, tuple):
                turns = turns[min(number, len(turns) - 1)]
            return Script(load_domain(task.domain), turns)

        asyncio.run(sample(store, policy, f"client-{number}", concurrency=order or 1))
    return store


def four_branches(seed=11):
    """The plan's triage example. All four share the first turn, which finds the agent and opens
    the ticket: a success, a wrong owner, a success with a repeated read, and a broken call."""
    domain, task, compiled = triage(seed=seed)
    first, second, reply = compiled.golden
    label, assign = second
    agents = domain.make_backend(seed).initial_state()["agents"]
    right = assign.args["agent_id"]
    wrong = next(k for k, r in sorted(agents.items()) if k != right and r["available"])
    stray = type(assign)("assign", {**assign.args, "agent_id": wrong})
    broken = Malformed('[TOOL_CALLS]triage__assign[ARGS]{"ticket_id":')
    return task, [
        [first, [label, assign], reply],
        [first, [label, stray], reply],
        [first, [first[0]], [label, assign], reply],
        [first, broken],
    ]


class VllmLike:
    """Answers /v1/models, /tokenize and chat requests like vLLM with one adapter."""

    def __init__(self, family, replies, adapter="sft@" + "a" * 40, extra_token=False):
        self.family, self.replies = family, list(replies)
        self.adapter, self.extra = adapter, extra_token

    def answer(self, body):
        return self.replies.pop(0)

    def __call__(self, request):
        if request.url.path == "/v1/models":
            card = {"id": "sft", "root": "org/base", "parent": None}
            if self.adapter:
                card = {"id": "sft", "root": f"/tmp/x/{self.adapter}", "parent": "sft-base"}
            return httpx.Response(200, json={"data": [card]})
        body = json.loads(request.content)
        if request.url.path == "/tokenize":
            messages = [Message(role=m["role"], content=m["content"]) for m in body["messages"]]
            tools = [
                ToolSpec(
                    name=canonical_name(t["function"]["name"]),
                    description=t["function"]["description"],
                    parameters=t["function"]["parameters"],
                    domain="triage",
                    mutates=False,
                )
                for t in body["tools"]
            ]
            text = inference_prompt(self.family, messages, tools)
            ids = self.family.tokenizer.encode(text, add_special_tokens=False).ids
            ids += [1] * self.extra
            return httpx.Response(200, json={"count": len(ids), "tokens": ids})
        assert body["model"] == "sft"
        text = self.answer(body)
        choice = {"message": {"content": text}, "finish_reason": "stop"}
        return httpx.Response(200, json={"choices": [choice], "usage": {}})


def imported(number, chosen="ask", rejected="call"):
    replies = {
        "ask": Message(role="assistant", content=f"Which city do you mean, number {number}?"),
        "call": Message(
            role="assistant",
            tool_calls=[ToolCall(id="call_1_0", name="weather", arguments={"city": "x"})],
        ),
        "text": Message(role="assistant", content="It is sunny."),
    }
    kinds = {"ask": "clarify", "call": "call", "text": "direct"}
    return ImportedPreference(
        example_id=f"when2call/train_pref/{number:05d}",
        source="when2call",
        license="CC-BY-4.0",
        checks=["roles"],
        prompt=[Message(role="user", content=f"How is the weather for request {number}?")],
        chosen=[replies[chosen]],
        rejected=[replies[rejected]],
        chosen_behavior=kinds[chosen],
        rejected_behavior=kinds[rejected],
        tools=[ImportedTool(name="weather", description="Weather.", parameters={"type": "object"})],
        lineage=Lineage(
            dataset="d",
            config="c",
            revision="r",
            file="f",
            split="train",
            row_key=str(number),
            row_sha256="0" * 64,
            generators=["mistralai/Mixtral-8x22B-Instruct-v0.1"],
        ),
    )
