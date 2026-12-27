"""Does a server read and write what the model was trained on? Asked before anything is scored.

Three questions, with the very requests that scoring sends: are the prompt tokens the ones that
training used, does generation end at the right tokens, and do tool-call markers reach our parser?
The expected answers are in configs/export/prompts.
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from temper_engine.llm import GREEDY, ChatEndpoint, ChatPolicy, EndpointError
from temper_sandbox.core.records import Message, ToolSpec

FORCED = 100  # added to a token's logit; the largest value that vLLM accepts


def first_difference(expected: Sequence[Any], found: Sequence[Any]) -> int | None:
    for position, (left, right) in enumerate(zip(expected, found, strict=False)):
        if left != right:
            return position
    return None if len(expected) == len(found) else min(len(expected), len(found))


def requests(document: Mapping[str, Any], endpoint: ChatEndpoint) -> list[dict[str, Any]]:
    """The bodies that a scored episode would send for these conversations."""
    policy = ChatPolicy(endpoint, document["parser"], GREEDY)
    found = []
    for case in document["cases"]:
        messages = [Message.model_validate(row) for row in case["messages"]]
        tools = [
            ToolSpec(**row, domain=row["name"].split(".")[0], mutates=False)
            for row in case["tools"]
        ]
        found.append(policy.request(messages, tools))
    return found


async def server_kind(endpoint: ChatEndpoint) -> tuple[str, dict[str, Any]]:
    card = (await endpoint.models()).get(endpoint.model)
    if card is None:
        raise EndpointError(f"the endpoint does not serve {endpoint.model}")
    return ("llama-server" if card.get("owned_by") == "llamacpp" else "vllm"), card


async def identity(endpoint: ChatEndpoint, kind: str, card: Mapping[str, Any]) -> str:
    """The path of the loaded weights, which serve.py names after the staged revision."""
    if kind == "vllm":
        return str(card.get("root") or "")
    return (await endpoint.properties()).get("model_path") or ""


async def verify_weights(endpoint: ChatEndpoint, expected: str) -> None:
    """Check the revision directory used by serve.py or serve-adapter, including for resume."""
    kind, card = await server_kind(endpoint)
    path = Path(await identity(endpoint, kind, card))
    directory = path.parent if kind == "llama-server" else path
    if directory.name != expected:
        raise EndpointError(f"expected weights {expected}, got {directory.name or 'no revision'}")


async def _prompt(endpoint: ChatEndpoint, kind: str, body: dict[str, Any]) -> dict[str, Any]:
    if kind == "vllm":
        return {"ids": (await endpoint.tokenize(body))["tokens"]}
    keys = ("messages", "tools", "tool_choice", "chat_template_kwargs")
    text = (await endpoint.ask("apply-template", {k: body[k] for k in keys if k in body}))["prompt"]
    settings = {"content": text, "add_special": True, "parse_special": True}
    return {"text": text, "ids": (await endpoint.ask("tokenize", settings))["tokens"]}


async def check(endpoint: ChatEndpoint, document: Mapping[str, Any]) -> dict[str, Any]:
    """Every difference with its position. An empty `problems` list means that scoring may start."""
    kind, card = await server_kind(endpoint)
    problems: list[dict[str, Any]] = []
    bodies = requests(document, endpoint)
    for case, body in zip(document["cases"], bodies, strict=True):
        found = await _prompt(endpoint, kind, body)
        at = first_difference(case["ids"], found["ids"])
        # The prompt of a real completion counts too: a server may treat the two paths differently.
        reply = await endpoint.complete({**body, "max_tokens": 1})
        used = reply["usage"]["prompt_tokens"]
        if at is not None or used != len(case["ids"]):
            problem = {"case": case["id"], "expected": len(case["ids"]), "used": used, "token": at}
            if at is not None:
                problem |= {"ids": [case["ids"][at : at + 5], found["ids"][at : at + 5]]}
            if "text" in found:
                expected = case["text"]
                # llama-server leaves out the first token, which its tokenizer adds again.
                expected = expected[len(expected) - len(expected.removeprefix(_bos(document))) :]
                spot = first_difference(expected, found["text"]) or 0
                around = slice(max(0, spot - 20), spot + 40)
                problem |= {"character": spot, "text": [expected[around], found["text"][around]]}
            problems.append(problem)
    probe = {**bodies[0], "max_tokens": 4}
    for token, number in document["stops"].items():
        choice, used = await _force(endpoint, probe, number)
        if choice["finish_reason"] != "stop" or used != 1:
            problems.append({"stop": token, "finish_reason": choice["finish_reason"], "used": used})
    for token, number in document["markers"].items():
        choice, _ = await _force(endpoint, probe, number)
        if token not in (choice["message"].get("content") or ""):
            problems.append({"marker": token, "content": choice["message"].get("content")})
    return {
        "server": kind,
        "model": endpoint.model,
        "weights": await identity(endpoint, kind, card),
        "prompts": len(bodies),
        "problems": problems,
    }


def _bos(document: Mapping[str, Any]) -> str:
    return {"gemma4": "<bos>", "ministral3": "<s>"}[document["parser"]]


async def _force(endpoint: ChatEndpoint, body: dict[str, Any], token: int) -> tuple[Any, int]:
    reply = await endpoint.complete({**body, "logit_bias": {str(token): FORCED}})
    return reply["choices"][0], reply["usage"]["completion_tokens"]


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text("utf-8"))
