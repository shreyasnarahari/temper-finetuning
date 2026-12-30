"""A policy backed by an OpenAI-compatible endpoint.

The server applies the model's own chat template, but the reply is parsed here. That keeps the raw
text, and it means that training, evaluation and GRPO all agree on what counts as a valid call.

Durations come from the event loop's monotonic clock. They are logged for tuning and never reach a
record, an ID or a decision.
"""

import asyncio
import json
import os
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx
from temper_sandbox.core.errors import MalformedReplyError, PolicyTransportError
from temper_sandbox.core.hashing import canonical_json
from temper_sandbox.core.records import Message, ToolSpec

from .parsers import Family, parse_reply
from .wire import wire_messages, wire_tools

RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
# How vLLM and llama-server refuse a conversation that is too long. Both answer HTTP 400.
_TOO_LONG = re.compile(
    r"maximum context length|maximum model length|exceed_context_size_error"
    r"|exceeds the available context size",
    re.I,
)


class EndpointError(RuntimeError):
    """The endpoint refused the request for a reason that a retry cannot fix."""


class ContextOverflowError(PolicyTransportError):
    """The conversation no longer fits. Truncating it could remove the tool contract."""


@dataclass(frozen=True)
class RequestLog:
    """One HTTP attempt. A retried request leaves several of these."""

    outcome: str  # "ok", an HTTP status or the transport error
    queue_seconds: float
    total_seconds: float
    first_token_seconds: float | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    finish_reason: str | None = None
    request_id: str | None = None


Observer = Callable[[RequestLog], None]


@dataclass(frozen=True)
class Decoding:
    temperature: float
    top_p: float = 1.0
    top_k: int | None = None
    max_tokens: int = 1024


# Reliability runs use each family's recommended sampling. Greedy runs are the same for all.
GREEDY = Decoding(temperature=0.0)
SAMPLED: dict[Family, Decoding] = {
    "gemma4": Decoding(temperature=1.0, top_p=0.95, top_k=64),
    "ministral3": Decoding(temperature=0.1),
}


@dataclass
class ChatEndpoint:
    """One served model with pooled connections and a shared concurrency limit."""

    base_url: str
    model: str
    api_key: str | None = None
    concurrency: int = 64
    attempts: int = 4
    timeout: float = 120.0
    transport: httpx.AsyncBaseTransport | None = None
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    stream: bool = False  # needed to measure the time to the first token
    context: int | None = None  # tokens for prompt and reply together; None disables the check
    _client: httpx.AsyncClient = field(init=False, repr=False)
    _slots: asyncio.Semaphore = field(init=False, repr=False)

    @classmethod
    def from_environment(cls, environment: Mapping[str, str] = os.environ, **options: Any) -> Any:
        try:
            url, model = environment["TEMPER_LLM_BASE_URL"], environment["TEMPER_LLM_MODEL"]
        except KeyError as error:
            raise EndpointError(f"{error.args[0]} is not set; run temper-cloud serve") from None
        return cls(url, model, environment.get("VLLM_API_KEY"), **options)

    async def __aenter__(self) -> "ChatEndpoint":
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        limits = httpx.Limits(max_connections=self.concurrency)
        self._client = httpx.AsyncClient(
            base_url=self.base_url.rstrip("/") + "/",
            headers=headers,
            timeout=self.timeout,
            limits=limits,
            transport=self.transport,
        )
        self._slots = asyncio.Semaphore(self.concurrency)
        return self

    async def __aexit__(self, *error: object) -> None:
        await self._client.aclose()

    async def verify(self, expected: str | None = None) -> None:
        """Stop before the first rollout if the key, the model or its context is wrong."""
        served = await self.models()
        name = expected or self.model
        if name not in served or name != self.model:
            raise EndpointError(f"the endpoint serves {sorted(served)}, not {name}")
        limit = served[name].get("max_model_len")
        if self.context and limit and limit < self.context:
            raise EndpointError(f"{name} accepts {limit} tokens, the campaign needs {self.context}")
        # Only vLLM lists its limit. llama-server says that a prompt is too long when it gets one.
        self.context = self.context or limit

    async def models(self) -> dict[str, dict[str, Any]]:
        """What the server lists. An adapter names its base as `parent` and its files as `root`."""
        listing = await self._send("GET", "models")
        return {row["id"]: row for row in listing["data"]}

    async def tokenize(self, body: dict[str, Any]) -> dict[str, Any]:
        """The prompt of a request as the server's own token IDs, and their `count`."""
        keys = ("model", "chat_template_kwargs", "messages", "tools")
        return await self.ask("tokenize", {key: body[key] for key in keys if key in body})

    async def ask(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        """A request outside the OpenAI interface, such as `apply-template` of llama-server."""
        root = self.base_url.rstrip("/").removesuffix("/v1")
        return await self._send("POST", f"{root}/{path}", body)

    async def properties(self) -> dict[str, Any]:
        """What llama-server says about the file it has loaded."""
        root = self.base_url.rstrip("/").removesuffix("/v1")
        return await self._send("GET", f"{root}/props")

    async def complete(
        self, body: dict[str, Any], observe: Observer | None = None
    ) -> dict[str, Any]:
        """Send one request. Repeats it unchanged after transient failures."""
        if self.stream:
            body = {**body, "stream": True, "stream_options": {"include_usage": True}}
        return await self._send("POST", "chat/completions", body, observe)

    async def ensure_fits(self, body: dict[str, Any]) -> None:
        """Refuse a conversation that would leave no room for the reply."""
        if self.context is None:
            return
        room = self.context - body["max_tokens"]
        prompt = {key: body[key] for key in ("messages", "tools")}
        # A token covers at least one byte, and the JSON keys outweigh the template's markers. Only
        # a prompt that could be too long is worth a request to the tokenizer.
        if len(canonical_json(prompt).encode("utf-8")) <= room:
            return
        counted = await self.tokenize(body)
        if counted["count"] > room:
            raise ContextOverflowError(f"the prompt has {counted['count']} tokens, {room} fit")

    async def _send(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        observe: Observer | None = None,
    ) -> dict[str, Any]:
        clock = asyncio.get_running_loop().time
        failure = "no attempt was made"
        for attempt in range(self.attempts):
            if attempt:
                await self.sleep(min(30.0, 2.0**attempt))
            asked = started = clock()
            first: float | None = None
            reply: dict[str, Any] = {}
            try:
                async with self._slots:
                    started = clock()
                    async with self._client.stream(method, path, json=body) as response:
                        status = response.status_code
                        if status == 200 and body and body.get("stream"):
                            reply, first = await _read_stream(response, clock)
                        else:
                            await response.aread()
                            reply = response.json() if status == 200 else {}
                failure = "ok" if status == 200 else f"HTTP {status}"
            except httpx.TransportError as error:
                status, failure = 0, type(error).__name__
            except json.JSONDecodeError:
                status, failure = 0, "unreadable reply"
            if observe is not None:
                usage = reply.get("usage") or {}
                choices = reply.get("choices") or [{}]
                observe(
                    RequestLog(
                        outcome=failure,
                        queue_seconds=started - asked,
                        total_seconds=clock() - started,
                        first_token_seconds=None if first is None else first - started,
                        tokens_in=usage.get("prompt_tokens", 0),
                        tokens_out=usage.get("completion_tokens", 0),
                        finish_reason=choices[0].get("finish_reason"),
                        request_id=reply.get("id"),
                    )
                )
            if status == 200:
                return reply
            if status == 400 and _TOO_LONG.search(response.text):
                raise ContextOverflowError(response.text[:300])
            if status and status not in RETRY_STATUS:
                raise EndpointError(f"{failure}: {response.text[:300]}")
        raise PolicyTransportError(f"{failure} after {self.attempts} attempts")


async def _read_stream(
    response: httpx.Response, clock: Callable[[], float]
) -> tuple[dict[str, Any], float | None]:
    """Join server-sent events into the shape of an ordinary reply."""
    text: list[str] = []
    finish, usage, identifier, first = None, None, None, None
    async for line in response.aiter_lines():
        if not line.startswith("data:"):
            continue
        payload = line.removeprefix("data:").strip()
        if payload == "[DONE]":
            break
        event = json.loads(payload)
        if "error" in event:
            raise httpx.RemoteProtocolError("the server reported an error in mid-stream")
        identifier = identifier or event.get("id")
        usage = event.get("usage") or usage
        for choice in event.get("choices") or ():
            piece = (choice.get("delta") or {}).get("content")
            if piece:
                first = clock() if first is None else first
                text.append(piece)
            finish = choice.get("finish_reason") or finish
    if finish is None:
        # A dropped connection must not look like a short answer.
        raise httpx.RemoteProtocolError("the stream ended without a finish reason")
    choice = {"message": {"content": "".join(text)}, "finish_reason": finish}
    return {"id": identifier, "choices": [choice], "usage": usage or {}}, first


class ChatPolicy:
    """One episode's view of an endpoint. Create a new one for every attempt."""

    def __init__(
        self,
        endpoint: ChatEndpoint,
        family: Family,
        decoding: Decoding,
        seed: int = 0,
        observe: Observer | None = None,
        *,
        overflow_is_a_reply: bool = False,
    ) -> None:
        self._endpoint = endpoint
        self._overflow_is_a_reply = overflow_is_a_reply
        self._observe = observe
        self._family = family
        self._decoding = decoding
        self._seed = seed
        self.raw_turns: list[str] = []
        self.usage = (0, 0)

    def request(self, messages: list[Message], tools: list[ToolSpec]) -> dict[str, Any]:
        decoding = self._decoding
        body: dict[str, Any] = {
            "model": self._endpoint.model,
            "messages": wire_messages(messages),
            "tools": wire_tools(tools),
            # The declarations stay in the prompt, but the server returns the text unparsed.
            "tool_choice": "none",
            "skip_special_tokens": False,
            "temperature": decoding.temperature,
            "top_p": decoding.top_p,
            "max_tokens": decoding.max_tokens,
            "seed": self._seed,
        }
        if decoding.top_k is not None:
            body["top_k"] = decoding.top_k
        if self._family == "gemma4":
            body["chat_template_kwargs"] = {"enable_thinking": False}
        return body

    async def act(self, messages: list[Message], tools: list[ToolSpec]) -> Message:
        body = self.request(messages, tools)
        try:
            await self._endpoint.ensure_fits(body)
            reply = await self._endpoint.complete(body, self._observe)
        except ContextOverflowError as error:
            if not self._overflow_is_a_reply:
                raise
            raise MalformedReplyError("", f"no room for a reply: {error}") from error
        choice, usage = reply["choices"][0], reply.get("usage") or {}
        text = choice["message"].get("content") or ""
        self.raw_turns.append(text)
        self.usage = (
            self.usage[0] + usage.get("prompt_tokens", 0),
            self.usage[1] + usage.get("completion_tokens", 0),
        )
        if choice.get("finish_reason") == "length":
            raise MalformedReplyError(text, "cut off at the token limit")
        return parse_reply(self._family, text)
