"""RunPod pods through REST v2.

The source plan targets REST v1, which RunPod retired on 2026-11-15. See docs/adr/0002.
"""

import json
import os
import time
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import httpx

from ..config import RunPodSettings
from ..environment import container_environment
from ..exits import STOPPED
from ..money import micro_usd
from ..prices import Rate, runpod_cpu_rate, runpod_rate
from ..resolve import SubmissionPlan
from ..spec import JobSpec
from .base import (
    TERMINAL,
    AuthError,
    BaseProvider,
    CapacityError,
    ProviderError,
    Status,
    UnknownSubmissionError,
)

API = "https://api.runpod.io"
KEY_NAME = "RUNPOD_API_KEY"
ADA = ["NVIDIA L40S", "NVIDIA RTX 6000 Ada Generation", "NVIDIA L40"]
AMPERE = ["NVIDIA RTX A6000", "NVIDIA A40"]
NAME_PREFIX = "temper-"
SELF_STOP_SECONDS = 120


def candidates(job: JobSpec) -> list[str]:
    """GPU types in order of preference. A v2 pod takes one type, so the fallback is ours."""
    if job.gpu is None:
        return []
    return ADA if job.gpu == "48gb-ada" else ADA + AMPERE


def rate(job: JobSpec) -> Rate:
    if job.cpu is not None:
        return runpod_cpu_rate(job.cpu)
    return runpod_rate(candidates(job))


def pod_name(attempt_id: str) -> str:
    return f"{NAME_PREFIX}{attempt_id}"


def normalize(pod: Mapping[str, Any]) -> Status:
    raw = pod["status"]
    exit_code = (pod.get("restarts") or {}).get("lastExitCode")
    detail = {
        "provider_status": raw,
        "exit_code": exit_code,
        "gpu": (pod.get("gpu") or {}).get("id"),
    }
    if raw in ("PROVISIONING", "STARTING"):
        return Status("queued", detail)
    if raw == "RUNNING":
        return Status("running", detail)
    if raw == "ERROR":
        return Status("failed", detail)
    if raw == "EXITED" and exit_code is not None:
        if exit_code == 0:
            return Status("done", detail)
        return Status("stopped" if exit_code in STOPPED else "failed", detail)
    if raw in ("EXITED", "TERMINATED"):
        return Status("stopped", detail)
    raise ProviderError(f"RunPod reported an unknown pod status {raw!r}")


class RunPodProvider(BaseProvider):
    name = "runpod"
    submit_seconds = 1500.0  # three requests and nine lookups that each time out and are repeated

    def __init__(
        self,
        settings: RunPodSettings,
        *,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(clock=clock, sleep=sleep)
        self._settings = settings
        self._key = api_key
        self._transport = transport
        self._unclear: dict[str, int] = {}  # attempt ID to the GPU type whose reply was lost

    # Requests

    def _request(self, method: str, path: str, **options: Any) -> httpx.Response:
        key = self._key or os.environ.get(KEY_NAME)
        if not key:
            raise AuthError(f"{KEY_NAME} is not set")
        headers = {"Authorization": f"Bearer {key}", **options.pop("headers", {})}
        with httpx.Client(base_url=API, transport=self._transport, timeout=30.0) as client:
            response = client.request(method, path, headers=headers, **options)
        if response.status_code == 401:
            raise AuthError("RunPod rejected the API key")
        return response

    def _get(self, path: str, **options: Any) -> Any:
        """Read with a few retries. Reads never allocate, so repeating them is safe."""
        for attempt in range(4):
            try:
                response = self._request("GET", path, **options)
            except httpx.TransportError as error:
                failure = type(error).__name__
            else:
                if response.status_code < 400:
                    return response.json()
                if response.status_code == 404:
                    return None
                failure = _problem(response)
                if response.status_code != 429 and response.status_code < 500:
                    raise ProviderError(f"GET {path}: {failure}")
            self._sleep(2.0**attempt)
        raise ProviderError(f"GET {path} kept failing: {failure}")

    def render(self, plan: SubmissionPlan) -> dict[str, Any]:
        return {
            "method": "POST",
            "url": f"{API}/v2/pods",
            "gpu_candidates": candidates(plan.job),
            "body": self._body(plan, candidates(plan.job)[0]),
        }

    def _body(self, plan: SubmissionPlan, gpu: str) -> dict[str, Any]:
        job, settings = plan.job, self._settings
        environment = container_environment(plan)
        for name in job.secrets:
            environment[name] = f"{{{{ RUNPOD_SECRET_{name} }}}}"
        body: dict[str, Any] = {
            "name": pod_name(job.attempt_id),
            "image": job.image_ref,
            "cloud": "SECURE",
            "gpu": {"id": gpu, "count": 1},
            "disk": job.disk_gb or settings.container_disk_gb,
            "cmd": ["python", "-m", "temper_cloud.entrypoint"],
            "env": environment,
            # The pod stops when the entrypoint exits, and at stopAt even if the entrypoint hangs.
            "restarts": {"policy": "NEVER"},
            "stopAt": plan.stop_at.isoformat(),
        }
        if settings.registry_id:
            body["registry"] = settings.registry_id
        if settings.data_center_ids:
            body["dataCenterIds"] = list(settings.data_center_ids)
        if settings.network_volume_id:
            mount = {"volumeId": settings.network_volume_id, "path": job.cache_dir}
            body["mounts"] = {"network": [mount]}
        if job.port is not None:
            body["ports"] = [f"{job.port}/http"]
        return body

    def create(self, plan: SubmissionPlan) -> str:
        """Try each GPU type once. The idempotency key makes a repeated request return one pod.

        The key covers one GPU type. So a repeated call goes on at the type whose reply was lost.
        An earlier type could have capacity by now and would become a second pod.
        """
        attempt, problems = plan.job.attempt_id, {}
        types = candidates(plan.job)
        for index in range(self._unclear.get(attempt, 0), len(types)):
            gpu = types[index]
            headers = {"Idempotency-Key": f"{attempt}-g{index}"}
            self._unclear[attempt] = index
            try:
                response = self._request(
                    "POST", "/v2/pods", json=self._body(plan, gpu), headers=headers
                )
            except httpx.TransportError as error:
                raise UnknownSubmissionError(
                    f"no reply to the pod request ({type(error).__name__})"
                ) from error
            code = response.status_code
            if code == 201:
                return response.json()["id"]
            if code >= 500:
                raise UnknownSubmissionError(f"RunPod answered {code} to the pod request")
            problems[gpu] = _problem(response)
            # 400 covers both a missing GPU and a broken rule; 403 is a pool we cannot use.
            if code not in (400, 403):
                raise ProviderError(f"RunPod refused the pod: {problems[gpu]}")
        raise CapacityError(f"no GPU type could be placed: {problems}")

    def _pods(self) -> Iterator[dict[str, Any]]:
        cursor: str | None = None
        while True:
            page = self._get("/v2/pods", params={"cursor": cursor} if cursor else {}) or {}
            yield from page.get("pods", [])
            pagination = page.get("pagination") or {}
            if not pagination.get("hasNextPage"):
                return
            cursor = pagination["nextCursor"]

    def live_attempts(self) -> dict[str, str]:
        return {
            pod["name"].removeprefix(NAME_PREFIX): pod["id"]
            for pod in self._pods()
            if pod["name"].startswith(NAME_PREFIX) and normalize(pod).state not in TERMINAL
        }

    def find(self, attempt_id: str) -> str | None:
        matches = [pod["id"] for pod in self._pods() if pod["name"] == pod_name(attempt_id)]
        if len(matches) > 1:
            raise ProviderError(f"attempt {attempt_id} owns several pods: {matches}")
        return matches[0] if matches else None

    def describe(self, handle: str) -> Status:
        pod = self._get(f"/v2/pods/{handle}")
        if pod is None:
            return Status("stopped", {"provider_status": "NOT_FOUND"})
        return normalize(pod)

    def request_stop(self, handle: str) -> None:
        self._action(handle, "stop")

    def terminate(self, handle: str) -> None:
        """Delete the pod and its container disk. Logs go with it."""
        self._action(handle, "terminate")

    def _action(self, handle: str, action: str) -> None:
        for attempt in range(4):
            try:
                response = self._request(
                    "POST", f"/v2/pods/{handle}/action", json={"action": action}
                )
            except httpx.TransportError as error:
                failure = type(error).__name__
            else:
                # 404 is already gone. 409 means the pod left the state that allows this action.
                if response.status_code < 400 or response.status_code in (404, 409):
                    return
                failure = _problem(response)
                if response.status_code != 429 and response.status_code < 500:
                    raise ProviderError(f"{action} {handle}: {failure}")
            self._sleep(2.0**attempt)
        raise ProviderError(f"{action} {handle} kept failing: {failure}")

    def base_url(self, handle: str, plan: SubmissionPlan) -> str:
        return f"https://{handle}-{plan.job.port}.proxy.runpod.net/v1"

    def logs(self, handle: str, follow: bool = False) -> Iterator[str]:
        """Stream container output. Without follow, stop once the backlog goes quiet."""
        key = self._key or os.environ.get(KEY_NAME)
        if not key:
            raise AuthError(f"{KEY_NAME} is not set")
        timeout = httpx.Timeout(30.0, read=None if follow else 5.0)
        headers = {"Authorization": f"Bearer {key}", "Accept": "text/event-stream"}
        params = {"source": "container", "tail": "1000"}
        with httpx.Client(base_url=API, transport=self._transport, timeout=timeout) as client:
            url = f"/v2/pods/{handle}/logs"
            with client.stream("GET", url, headers=headers, params=params) as response:
                if response.status_code >= 400:
                    raise ProviderError(f"logs for {handle}: HTTP {response.status_code}")
                try:
                    for line in response.iter_lines():
                        if line.startswith("data:"):
                            yield json.loads(line[5:])["line"]
                except httpx.ReadTimeout:
                    return

    def billed(self, handle: str) -> tuple[int, float] | None:
        """Actual charge in micro-dollars and billed seconds, once RunPod has reported them."""
        payload = self._get("/v2/billing/pods", params={"podId": handle}) or {}
        records = payload.get("records", [])
        if not records:
            return None
        dollars = sum(Decimal(str(record["totalAmount"])) for record in records)
        return micro_usd(dollars), sum(record["timeBilledMs"] for record in records) / 1000

    # Read-only checks for doctor

    def catalog(self) -> list[dict[str, Any]]:
        params = {"include": "AVAILABILITY", "product": "POD"}
        return (self._get("/v2/catalog/gpus", params=params) or {}).get("gpus", [])

    def registry_ids(self) -> list[str]:
        return [entry["id"] for entry in (self._get("/v2/registries") or {})["registries"]]

    def secret_names(self) -> list[str]:
        payload = self._get("/v2/account/secrets") or {}
        return [entry["name"] for entry in payload.get("secrets", [])]


def _problem(response: httpx.Response) -> str:
    """Status and the provider's explanation, without echoing the request."""
    try:
        body = response.json()
        text = body.get("detail") or body.get("title") or ""
    except (ValueError, AttributeError):
        text = ""
    return f"HTTP {response.status_code} {text}".strip()


def stop_self(
    environment: Mapping[str, str],
    transport: httpx.BaseTransport | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> str:
    """Make sure the pod this process runs in stops, without hiding its exit code.

    The pod stops by itself when the entrypoint exits (restart policy NEVER). Stopping it through
    the API first would kill this process and record 143 in place of the real result. So move the
    provider-side stop time close instead, and stop directly only if that is refused.
    """
    pod = environment.get("RUNPOD_POD_ID")
    if not pod:
        raise ProviderError("RUNPOD_POD_ID is not set")
    provider = RunPodProvider(
        RunPodSettings(), api_key=environment.get(KEY_NAME), transport=transport
    )
    stop_at = (now() + timedelta(seconds=SELF_STOP_SECONDS)).isoformat()
    try:
        response = provider._request("PATCH", f"/v2/pods/{pod}", json={"stopAt": stop_at})
        if response.status_code < 400:
            return f"{pod} stops when this process exits, or at {stop_at}"
        failure = _problem(response)
    except httpx.TransportError as error:
        failure = type(error).__name__
    provider.request_stop(pod)
    return f"stop requested for {pod} after the stop time was refused ({failure})"
