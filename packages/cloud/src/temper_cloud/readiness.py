"""Bounded readiness polling for OpenAI-compatible endpoints."""

import time
from collections.abc import Callable, Mapping

import httpx

ModelProbe = Callable[[], list[str]]


class NotReadyError(RuntimeError):
    """The endpoint never served the requested model within the time allowed."""


def http_probe(
    base_url: str,
    api_key: str | None,
    *,
    transport: httpx.BaseTransport | None = None,
    timeout: float = 5.0,
) -> ModelProbe:
    headers: Mapping[str, str] = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def probe() -> list[str]:
        with httpx.Client(transport=transport, timeout=timeout) as client:
            response = client.get(f"{base_url}/models", headers=headers)
            response.raise_for_status()
            return [entry["id"] for entry in response.json()["data"]]

    return probe


def wait_ready(
    probe: ModelProbe,
    model: str,
    *,
    timeout: float,
    interval: float = 5.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    still_alive: Callable[[], bool] = lambda: True,
) -> int:
    """Poll until the requested model is listed. Returns the number of probes used."""
    deadline = clock() + timeout
    last = "no reply yet"
    attempts = 0
    while True:
        attempts += 1
        try:
            models = probe()
            if model in models:
                return attempts
            last = f"serving {models}, not {model}"
        except (httpx.HTTPError, OSError, KeyError, TypeError, ValueError) as error:
            last = type(error).__name__
        if not still_alive():
            raise NotReadyError(f"the server exited before it was ready ({last})")
        if clock() + interval > deadline:
            raise NotReadyError(f"not ready after {timeout:.0f}s ({last})")
        sleep(interval)
