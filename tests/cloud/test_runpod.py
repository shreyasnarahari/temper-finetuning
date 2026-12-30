"""The RunPod adapter against a scripted v2 API."""

import json
from datetime import timedelta

import httpx
import pytest
from fake_providers import KEY, FakeRunPod
from support import BATCH, DOLLAR, NOW, SERVE, FakeTime, config, make_plan
from temper_cloud.exits import INTERRUPTED, LIMIT_REACHED, PLANNED_STOP
from temper_cloud.launch import launch, refresh, serve
from temper_cloud.ledger import Ledger
from temper_cloud.providers.base import (
    AuthError,
    CapacityError,
    ProviderError,
    StopFailedError,
    UnknownSubmissionError,
)
from temper_cloud.providers.runpod import ADA, AMPERE, RunPodProvider, stop_self


@pytest.fixture
def api():
    return FakeRunPod()


@pytest.fixture
def time():
    return FakeTime()


@pytest.fixture
def provider(api, time):
    return RunPodProvider(
        config().runpod,
        api_key=KEY,
        transport=httpx.MockTransport(api),
        clock=time.clock,
        sleep=time.sleep,
    )


def exited(code):
    return {"status": "EXITED", "restarts": {"lastExitCode": code}}


def test_the_request_matches_the_v2_contract(api, provider, tmp_path):
    provider.submit(make_plan(tmp_path, SERVE))
    (body,) = api.sent("POST", "/v2/pods")
    assert body["name"] == "temper-a1"
    assert body["image"].startswith("ghcr.io/example/temper-serve@sha256:")
    assert body["registry"] == "reg-1"
    assert body["gpu"] == {"id": "NVIDIA L40S", "count": 1}
    assert body["mounts"] == {"network": [{"volumeId": "vol-1", "path": "/cache"}]}
    assert body["ports"] == ["8000/http"]
    assert body["cmd"] == ["python", "-m", "temper_cloud.entrypoint"]
    assert body["restarts"] == {"policy": "NEVER"}
    assert body["stopAt"] == (NOW + timedelta(hours=2)).isoformat()
    assert body["env"]["HF_TOKEN"] == "{{ RUNPOD_SECRET_HF_TOKEN }}"
    assert KEY not in json.dumps(body)


def test_batch_pods_expose_nothing(api, provider, tmp_path):
    provider.submit(make_plan(tmp_path))
    assert "ports" not in api.sent("POST", "/v2/pods")[0]


def test_capacity_errors_move_to_the_next_gpu(api, provider, tmp_path):
    api.unplaceable = set(ADA[:2])
    handle = provider.submit(make_plan(tmp_path))
    assert api.pods[handle]["gpu"]["id"] == "NVIDIA L40"
    assert [b["gpu"]["id"] for b in api.sent("POST", "/v2/pods")] == ADA


def test_ampere_cards_are_tried_only_when_allowed(api, provider, tmp_path):
    api.unplaceable = set(ADA)
    with pytest.raises(CapacityError, match="no instances available"):
        provider.submit(make_plan(tmp_path))
    handle = provider.submit(make_plan(tmp_path, {**BATCH, "gpu": "48gb-any"}, attempt="a2"))
    assert api.pods[handle]["gpu"]["id"] == AMPERE[0]


@pytest.mark.parametrize(
    ("status", "error"), [(401, AuthError), (402, ProviderError), (422, ProviderError)]
)
def test_definite_refusals_are_not_retried(api, provider, tmp_path, status, error):
    api.create_errors = [httpx.Response(status, json={"detail": "no"})]
    with pytest.raises(error):
        provider.submit(make_plan(tmp_path))
    assert len(api.requests) == 1
    assert not api.pods


@pytest.mark.parametrize(
    "fault",
    [httpx.ReadTimeout("lost"), httpx.Response(502, json={"detail": "bad gateway"})],
    ids=["timeout", "502"],
)
def test_a_lost_response_allocates_once(api, provider, tmp_path, fault):
    api.create_faults = [fault]
    handle = provider.submit(make_plan(tmp_path))
    assert list(api.pods) == [handle]
    provider.request_stop(handle)
    assert api.pods[handle]["status"] == "EXITED"
    assert api.sent("POST", f"/v2/pods/{handle}/action") == [{"action": "stop"}]


def test_a_lost_response_with_a_slow_listing_still_allocates_once(api, provider, tmp_path):
    """The pod is not listed yet, so the retry must rely on the idempotency key."""
    api.create_faults = [httpx.ReadTimeout("lost")]
    api.hide_from_listing = 3
    handle = provider.submit(make_plan(tmp_path))
    assert list(api.pods) == [handle]
    assert len(api.sent("POST", "/v2/pods")) == 2


def test_an_unresolved_submission_keeps_its_reservation(api, provider, tmp_path):
    api.create_errors = [httpx.Response(503, json={}) for _ in range(3)]
    ledger = Ledger(tmp_path / "ledger.sqlite")
    with pytest.raises(UnknownSubmissionError):
        launch(provider, make_plan(tmp_path), ledger, 150 * DOLLAR)
    row = ledger.find("a1")
    assert (row["state"], row["handle"], row["settled"]) == ("unknown", None, None)


def test_a_refused_submission_releases_its_reservation(api, provider, tmp_path):
    api.create_errors = [httpx.Response(402, json={"detail": "balance"})]
    ledger = Ledger(tmp_path / "ledger.sqlite")
    with pytest.raises(ProviderError):
        launch(provider, make_plan(tmp_path), ledger, 150 * DOLLAR)
    row = ledger.find("a1")
    assert (row["state"], row["settled"]) == ("failed", 0)
    assert "hf_" not in row["detail"]


@pytest.mark.parametrize(
    ("pod", "state"),
    [
        ({"status": "PROVISIONING"}, "queued"),
        ({"status": "STARTING"}, "queued"),
        ({"status": "RUNNING"}, "running"),
        (exited(0), "done"),
        (exited(1), "failed"),
        (exited(137), "failed"),
        (exited(INTERRUPTED), "stopped"),
        (exited(PLANNED_STOP), "stopped"),
        (exited(LIMIT_REACHED), "stopped"),
        (exited(None), "stopped"),
        ({"status": "TERMINATED"}, "stopped"),
        ({"status": "ERROR"}, "failed"),
    ],
)
def test_states_are_normalized_with_their_detail(api, provider, tmp_path, pod, state):
    handle = provider.submit(make_plan(tmp_path))
    api.pods[handle].update({"restarts": {}, **pod})
    status = provider.describe(handle)
    assert status.state == state
    assert status.detail["provider_status"] == pod["status"]


def test_stop_confirms_with_the_provider_and_repeats_safely(api, provider, tmp_path):
    handle = provider.submit(make_plan(tmp_path))
    provider.stop(handle)
    provider.stop(handle)
    assert len(api.sent("POST", f"/v2/pods/{handle}/action")) == 1
    provider.stop("pod-that-never-existed")


def test_a_failed_stop_is_loud(api, provider, time, tmp_path):
    handle = provider.submit(make_plan(tmp_path))
    api.ignore_stop = True
    with pytest.raises(StopFailedError, match="still queued"):
        provider.stop(handle)
    assert time.now >= 120


def test_a_delayed_proxy_is_not_ready_and_a_wrong_model_is_torn_down(
    api, provider, tmp_path, monkeypatch
):
    replies = [httpx.ConnectError("proxy"), ["other"]]

    def probe():
        reply = replies.pop(0) if len(replies) > 1 else replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr("temper_cloud.providers.base.http_probe", lambda url, key: probe)
    with pytest.raises(Exception, match="serving"):
        provider.serve(make_plan(tmp_path, SERVE), api_key="k")
    assert [pod["status"] for pod in api.pods.values()] == ["EXITED"]


def test_serving_returns_the_proxy_address(api, provider, tmp_path, monkeypatch):
    urls = []

    def probe(url, key):
        urls.append(url)
        return lambda: ["google/teacher"]

    monkeypatch.setattr("temper_cloud.providers.base.http_probe", probe)
    endpoint = provider.serve(make_plan(tmp_path, SERVE), api_key="k")
    assert endpoint.base_url == "https://pod1-8000.proxy.runpod.net/v1"
    assert (endpoint.model, endpoint.handle, urls) == (
        "google/teacher",
        "pod1",
        [endpoint.base_url],
    )


def test_a_finished_pod_is_settled_once(api, provider, tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite")
    plan = make_plan(tmp_path)
    handle = launch(provider, plan, ledger, 150 * DOLLAR)
    api.pods[handle].update(exited(0))
    provider.billed = lambda handle: None  # billing records appear later
    row = refresh(provider, ledger, ledger.find("a1"), now=NOW + timedelta(minutes=30))
    assert (row["state"], row["settled"]) == ("done", 545_000)


def test_self_stop_moves_the_stop_time_and_keeps_the_exit_code(api, provider, tmp_path):
    handle = provider.submit(make_plan(tmp_path))
    api.pods[handle]["status"] = "RUNNING"
    environment = {"RUNPOD_POD_ID": handle, "RUNPOD_API_KEY": KEY}
    stop_self(environment, httpx.MockTransport(api), now=lambda: NOW)
    assert api.pods[handle]["stopAt"] == (NOW + timedelta(seconds=120)).isoformat()
    assert api.pods[handle]["status"] == "RUNNING"


def test_self_stop_falls_back_to_a_direct_stop(tmp_path):
    actions = []

    def handler(request):
        if request.method == "PATCH":
            return httpx.Response(403, json={"detail": "scope"})
        actions.append(json.loads(request.content))
        return httpx.Response(200, json={})

    environment = {"RUNPOD_POD_ID": "pod1", "RUNPOD_API_KEY": KEY}
    stop_self(environment, httpx.MockTransport(handler))
    assert actions == [{"action": "stop"}]


def test_logs_are_read_from_the_event_stream():
    lines = [json.dumps({"source": "container", "line": f"line {i}"}) for i in range(2)]
    stream = "".join(f"id: {i}\ndata: {line}\n\n" for i, line in enumerate(lines))
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=stream))
    provider = RunPodProvider(config().runpod, api_key=KEY, transport=transport)
    assert list(provider.logs("pod1")) == ["line 0", "line 1"]


def test_missing_credentials_stop_before_any_request(tmp_path):
    provider = RunPodProvider(config().runpod)
    with pytest.raises(AuthError, match="RUNPOD_API_KEY is not set"):
        provider.submit(make_plan(tmp_path))


def test_a_retry_goes_on_at_the_gpu_whose_reply_was_lost(api, provider, tmp_path):
    """The first card has capacity again by then. Starting over would place a second pod."""
    api.unplaceable = {ADA[0]}
    create, seen = api.create, []

    def lossy(key, body):
        seen.append(key)
        reply = create(key, body)
        if len(seen) == 2:
            api.unplaceable = set()
            raise httpx.ReadTimeout("lost")
        return reply

    api.create = lossy
    api.hide_from_listing = 3
    handle = provider.submit(make_plan(tmp_path))
    assert seen == ["a1-g0", "a1-g1", "a1-g1"]
    assert list(api.pods) == [handle]
    assert api.pods[handle]["gpu"]["id"] == ADA[1]


def listing_fails(api):
    """RunPod accepts the pod, loses the reply and then cannot list its pods."""
    api.create_faults = [httpx.ReadTimeout("lost")]
    api.listing = lambda: httpx.Response(503, json={})


def retry_is_refused(api):
    """The first request may have been accepted, so a refused second one proves nothing."""
    api.create_faults = [httpx.ReadTimeout("lost")]
    api.hide_from_listing = 3
    create = api.create

    def second(key, body):
        if api.pods:
            return httpx.Response(402, json={"detail": "balance"})
        return create(key, body)

    api.create = second


@pytest.mark.parametrize("trouble", [listing_fails, retry_is_refused])
def test_a_pod_that_may_be_running_is_never_free(api, provider, tmp_path, trouble):
    trouble(api)
    ledger = Ledger(tmp_path / "ledger.sqlite")
    with pytest.raises(UnknownSubmissionError):
        launch(provider, make_plan(tmp_path), ledger, 150 * DOLLAR)
    assert [pod["status"] for pod in api.pods.values()] == ["PROVISIONING"]
    row = ledger.find("a1")
    assert (row["state"], row["settled"]) == ("unknown", None)
    with pytest.raises(Exception, match="already has attempt a1"):
        launch(provider, make_plan(tmp_path, attempt="a2"), ledger, 150 * DOLLAR)


def test_an_endpoint_that_cannot_be_checked_keeps_its_reservation(
    api, provider, tmp_path, monkeypatch
):
    def lost(handle):
        raise ProviderError("GET /v2/pods/pod1 kept failing: HTTP 503")

    def refuse():
        raise httpx.ConnectError("proxy")

    monkeypatch.setattr("temper_cloud.providers.base.http_probe", lambda url, key: refuse)
    monkeypatch.setattr(provider, "describe", lost)
    ledger = Ledger(tmp_path / "ledger.sqlite")
    with pytest.raises(StopFailedError, match="kept failing"):
        serve(provider, make_plan(tmp_path, SERVE), ledger, 150 * DOLLAR, "k")
    row = ledger.find("a1")
    assert (row["state"], row["handle"], row["settled"]) == ("unknown", "pod1", None)


def test_an_endpoint_that_failed_and_was_stopped_is_charged(api, provider, tmp_path, monkeypatch):
    def refuse():
        raise httpx.ConnectError("proxy")

    monkeypatch.setattr("temper_cloud.providers.base.http_probe", lambda url, key: refuse)
    states = iter([ProviderError("one bad reply")])
    describe = provider.describe

    def once(handle):
        if error := next(states, None):
            raise error
        return describe(handle)

    monkeypatch.setattr(provider, "describe", once)
    provider.billed = lambda handle: None
    ledger = Ledger(tmp_path / "ledger.sqlite")
    with pytest.raises(ProviderError, match="one bad reply"):
        serve(provider, make_plan(tmp_path, SERVE), ledger, 150 * DOLLAR, "k")
    row = ledger.find("a1")
    assert row["state"] == "stopped"
    assert row["settled"] > 0
