"""A policy backed by an OpenAI-compatible endpoint.

The server applies the model's own chat template, but the reply is parsed here. That keeps the raw
text, and it means that training, evaluation and GRPO all agree on what counts as a valid call.
"""

import asyncio
import os
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx
from temper_sandbox.core.errors import MalformedReplyError, PolicyTransportError
from temper_sandbox.core.records import Message, ToolSpec

from .parsers import Family, parse_reply
from .wire import wire_messages, wire_tools

RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class EndpointError(RuntimeError):
    """The endpoint refused the request for a reason that a retry cannot fix."""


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

    async def complete(self, body: dict[str, Any]) -> dict[str, Any]:
        """Send one request. Repeats it unchanged after transient failures."""
        failure = "no attempt was made"
        for attempt in range(self.attempts):
            if attempt:
                await self.sleep(min(30.0, 2.0**attempt))
            try:
                async with self._slots:
                    response = await self._client.post("chat/completions", json=body)
            except httpx.TransportError as error:
                failure = type(error).__name__
                continue
            if response.status_code == 200:
                return response.json()
            failure = f"HTTP {response.status_code}"
            if response.status_code not in RETRY_STATUS:
                raise EndpointError(f"{failure}: {response.text[:300]}")
        raise PolicyTransportError(f"{failure} after {self.attempts} attempts")


class ChatPolicy:
    """One episode's view of an endpoint. Create a new one for every attempt."""

    def __init__(
        self, endpoint: ChatEndpoint, family: Family, decoding: Decoding, seed: int = 0
    ) -> None:
        self._endpoint = endpoint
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
        reply = await self._endpoint.complete(self.request(messages, tools))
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
