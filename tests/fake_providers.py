"""Scripted stand-ins for the RunPod v2 API and for Modal."""

import json

import httpx
from temper_cloud.providers.base import UnknownSubmissionError

KEY = "rpa_sentinelsentinelsentinel"


class FakeRunPod:
    """Allocates pods with v2 idempotency rules and keeps every request."""

    def __init__(self) -> None:
        self.pods: dict[str, dict] = {}
        self.keys: dict[str, tuple[str, dict]] = {}
        self.requests: list[httpx.Request] = []
        self.unplaceable: set[str] = set()
        self.create_faults: list = []  # exception or response to return after allocating
        self.create_errors: list[httpx.Response] = []  # returned without allocating
        self.statuses: list[dict] = []
        self.hide_from_listing = 0
        self.ignore_stop = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.runpod.io"
        assert request.headers["authorization"] == f"Bearer {KEY}"
        self.requests.append(request)
        path, method = request.url.path, request.method
        body = json.loads(request.content) if request.content else {}
        if (method, path) == ("POST", "/v2/pods"):
            return self.create(request.headers["idempotency-key"], body)
        if (method, path) == ("GET", "/v2/pods"):
            return self.listing()
        pod_id, _, tail = path.removeprefix("/v2/pods/").partition("/")
        pod = self.pods.get(pod_id)
        if pod is None:
            return httpx.Response(404, json={"title": "Not Found", "status": 404})
        if tail == "action":
            return self.action(pod, body["action"])
        if method == "PATCH":
            pod.update(body)
        elif self.statuses:
            pod.update(self.statuses.pop(0))
        return httpx.Response(200, json=pod)

    def create(self, key: str, body: dict) -> httpx.Response:
        if self.create_errors:
            return self.create_errors.pop(0)
        if key in self.keys:
            pod_id, original = self.keys[key]
            same = original == body
            return httpx.Response(201 if same else 409, json=self.pods[pod_id] if same else {})
        if body["gpu"]["id"] in self.unplaceable:
            return httpx.Response(400, json={"detail": "no instances available"})
        pod_id = f"pod{len(self.pods) + 1}"
        self.pods[pod_id] = {**body, "id": pod_id, "status": "PROVISIONING", "restarts": {}}
        self.keys[key] = (pod_id, body)
        if self.create_faults:
            fault = self.create_faults.pop(0)
            if isinstance(fault, Exception):
                raise fault
            return fault
        return httpx.Response(201, json=self.pods[pod_id])

    def listing(self) -> httpx.Response:
        if self.hide_from_listing:
            self.hide_from_listing -= 1
            return httpx.Response(200, json={"pods": [], "pagination": {"hasNextPage": False}})
        return httpx.Response(
            200, json={"pods": list(self.pods.values()), "pagination": {"hasNextPage": False}}
        )

    def action(self, pod: dict, action: str) -> httpx.Response:
        if pod["status"] in ("EXITED", "TERMINATED"):
            return httpx.Response(409, json={"detail": "not valid for the current status"})
        if not self.ignore_stop:
            pod["status"] = "EXITED"
        return httpx.Response(200, json=pod)

    def sent(self, method: str, path: str) -> list[dict]:
        found = [r for r in self.requests if r.method == method and r.url.path == path]
        return [json.loads(r.content) if r.content else {} for r in found]


class FakeGateway:
    def __init__(self):
        self.live: dict[str, dict] = {}
        self.calls: dict[str, str] = {}
        self.results: dict[str, dict] = {}
        self.lose_reply = 0
        self.stopped: list[str] = []

    def deploy(self, document):
        spec = json.loads(document)
        name = spec["modal"]["app"]
        assert self.live.get(name, {}).get("state") != "deployed", "two live apps for one attempt"
        self.live[name] = {"name": name, "state": "deployed", "tasks": "0"}
        if spec["kind"] == "serve":
            return {"call_id": None, "url": "https://example--temper.modal.run"}
        call = f"fc-{len(self.calls) + 1}"
        self.calls[call] = "PENDING"
        if self.lose_reply:
            self.lose_reply -= 1
            raise UnknownSubmissionError("lost")
        return {"call_id": call, "url": None}

    def apps(self):
        return list(self.live.values())

    def stop_app(self, name):
        self.stopped.append(name)
        self.live[name]["state"] = "stopped"
        for call, state in self.calls.items():
            if state == "PENDING":
                self.calls[call] = "TERMINATED"

    def call_status(self, call_id):
        return self.calls[call_id]

    def call_result(self, call_id):
        return self.results[call_id]

    def logs(self, name, follow):
        yield f"log from {name}"
