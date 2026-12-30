"""The Modal adapter against a scripted gateway, plus real imports of the app module."""

import json
import os
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import modal
import pytest
from fake_providers import FakeGateway
from support import BATCH, DOLLAR, SERVE, FakeTime, config, make_plan
from temper_cloud.exits import DONE, INTERRUPTED, LIMIT_REACHED
from temper_cloud.launch import launch, refresh
from temper_cloud.ledger import Ledger
from temper_cloud.providers.base import AuthError, ProviderError
from temper_cloud.providers.modal import ModalGateway, ModalProvider
from temper_cloud.providers.modal_spec import encode, render

CPU_JOB = {
    **{key: value for key, value in BATCH.items() if key != "gpu"},
    "name": "merge",
    "cpu": {"vcpus": 16, "ram_gb": 128},
    "max_hours": 2,
}


@pytest.fixture
def gateway():
    return FakeGateway()


@pytest.fixture
def provider(gateway):
    time = FakeTime()
    return ModalProvider(config().modal, gateway=gateway, clock=time.clock, sleep=time.sleep)


def test_lifecycle_and_detail(gateway, provider, tmp_path):
    handle = provider.submit(make_plan(tmp_path, provider="modal"))
    assert handle == "temper-a1/fc-1"
    assert provider.status(handle) == "queued"
    gateway.live["temper-a1"]["tasks"] = "1"
    assert provider.status(handle) == "running"
    gateway.calls["fc-1"] = "SUCCESS"
    gateway.results["fc-1"] = {"exit_code": DONE, "elapsed_seconds": 12.0}
    status = provider.describe(handle)
    assert (status.state, status.detail["provider_status"]) == ("done", "SUCCESS")
    assert list(provider.logs(handle)) == ["log from temper-a1"]


@pytest.mark.parametrize(
    ("raw", "code", "state"),
    [
        ("SUCCESS", 1, "failed"),
        ("SUCCESS", LIMIT_REACHED, "stopped"),
        ("SUCCESS", INTERRUPTED, "stopped"),
        ("FAILURE", None, "failed"),
        ("TIMEOUT", None, "failed"),
        ("INIT_FAILURE", None, "failed"),
        ("TERMINATED", None, "stopped"),
    ],
)
def test_terminal_states(gateway, provider, tmp_path, raw, code, state):
    handle = provider.submit(make_plan(tmp_path, provider="modal"))
    gateway.calls["fc-1"] = raw
    gateway.results["fc-1"] = {"exit_code": code}
    assert provider.status(handle) == state


def test_a_lost_reply_never_leaves_two_live_calls(gateway, provider, tmp_path):
    gateway.lose_reply = 1
    handle = provider.submit(make_plan(tmp_path, provider="modal"))
    assert gateway.stopped == ["temper-a1"]
    assert gateway.calls == {"fc-1": "TERMINATED", "fc-2": "PENDING"}
    assert handle == "temper-a1/fc-2"


def test_stop_is_idempotent(gateway, provider, tmp_path):
    handle = provider.submit(make_plan(tmp_path, provider="modal"))
    provider.stop(handle)
    provider.stop(handle)
    assert gateway.stopped == ["temper-a1"]
    assert provider.status(handle) == "stopped"


def test_relaunching_the_same_run_needs_the_first_attempt_to_end(gateway, provider, tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite")
    first = make_plan(tmp_path, provider="modal")
    handle = launch(provider, first, ledger, 150 * DOLLAR)
    second = make_plan(tmp_path, provider="modal", attempt="a2")
    with pytest.raises(Exception, match="already has attempt a1"):
        launch(provider, second, ledger, 150 * DOLLAR)
    provider.stop(handle)
    ledger.update("a1", state="stopped")
    assert launch(provider, second, ledger, 150 * DOLLAR) == "temper-a2/fc-2"


def test_endpoints_use_the_address_modal_assigned(provider, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "temper_cloud.providers.base.http_probe", lambda url, key: lambda: ["google/teacher"]
    )
    endpoint = provider.serve(make_plan(tmp_path, SERVE, "modal"), api_key="k")
    assert endpoint.base_url == "https://example--temper.modal.run/v1"
    assert provider.status(endpoint.handle) == "running"


DESCRIBE = """
import json, modal
seen = []
original = modal.App.function
def recording(self, *args, **options):
    seen.append(options)
    return original(self, *args, **options)
modal.App.function = recording
from temper_cloud.providers import modal_app
(options,) = seen
print(json.dumps({
    "app": modal_app.app.name,
    "function": options["name"],
    "gpu": options["gpu"],
    "cpu": options["cpu"],
    "memory": options["memory"],
    "timeout": options["timeout"],
    "retries": options["retries"].max_retries if "retries" in options else None,
    "scaledown_window": options.get("scaledown_window"),
    "volumes": {path: volume.name for path, volume in options["volumes"].items()},
}))
"""


def describe(document):
    environment = {**os.environ, "TEMPER_JOB_SPEC": document}
    result = subprocess.run(
        [sys.executable, "-c", DESCRIBE],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_each_interpreter_builds_its_own_function(tmp_path):
    """The real SDK accepts both apps, and neither inherits the other's settings."""
    settings = config().modal
    other = settings.model_copy(update={"volume": "other-cache"})
    documents = [
        encode(render(make_plan(tmp_path, BATCH, "modal"), settings)),
        encode(render(make_plan(tmp_path, CPU_JOB, "modal", attempt="a2"), other)),
        encode(render(make_plan(tmp_path, SERVE, "modal", attempt="a3"), settings)),
    ]
    with ThreadPoolExecutor(3) as pool:
        batch, merge, serve = pool.map(describe, documents)
    assert (batch["app"], batch["gpu"], batch["timeout"]) == ("temper-a1", "L40S", 3600)
    assert (batch["cpu"], batch["memory"]) == ([4, 4], [32768, 32768])
    assert (batch["function"], batch["retries"]) == ("run_job", 3)
    assert batch["volumes"] == {"/cache": "temper-cache"}
    assert (merge["app"], merge["gpu"], merge["timeout"]) == ("temper-a2", None, 7200)
    assert (merge["cpu"], merge["memory"]) == ([8, 8], [131072, 131072])
    assert merge["volumes"] == {"/cache": "other-cache"}
    assert (serve["function"], serve["scaledown_window"]) == ("serve_model", 900)
    assert serve["retries"] is None


def test_a_dropped_result_ends_the_attempt_and_is_charged_in_full(gateway, provider, tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite")
    plan = make_plan(tmp_path, provider="modal")
    handle = launch(provider, plan, ledger, 150 * DOLLAR)
    gateway.calls["fc-1"], gateway.results["fc-1"] = "SUCCESS", None
    assert provider.describe(handle).detail["result"] == "expired"
    row = refresh(provider, ledger, ledger.find("a1"), now=plan.stop_at + timedelta(days=9))
    assert (row["state"], row["settled"]) == ("stopped", plan.reserved)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (modal.exception.NotFoundError("no such call"), ProviderError),
        (modal.exception.ConnectionError("away"), ProviderError),
        (modal.exception.AuthError("bad token"), AuthError),
    ],
)
def test_the_gateway_translates_the_sdks_errors(monkeypatch, error, expected):
    class Call:
        def get_call_graph(self):
            raise error

        def get(self, timeout):
            raise error

    monkeypatch.setattr(modal.FunctionCall, "from_id", lambda call_id: Call())
    for ask in (ModalGateway().call_status, ModalGateway().call_result):
        with pytest.raises(expected, match=str(error)):
            ask("fc-1")


def test_the_gateway_reports_an_expired_result_as_none(monkeypatch):
    class Call:
        def get(self, timeout):
            raise modal.exception.OutputExpiredError

    monkeypatch.setattr(modal.FunctionCall, "from_id", lambda call_id: Call())
    assert ModalGateway().call_result("fc-1") is None


CONTAINER = """
import json, sys
from types import SimpleNamespace
from temper_cloud.providers import modal_app
stopped = []
modal_app.stop_app = lambda: stopped.append(1)
"""
RUN_JOB = """
import temper_cloud.entrypoint as entrypoint
outcome = SimpleNamespace(retryable=False, reason="completed", exit_code=0, cleanup_errors=[],
                          elapsed_seconds=60.0, earlier_seconds=18000.0)
entrypoint.execute = lambda environment: outcome
print(json.dumps(modal_app.run_job()))
"""
SERVE_MODEL = """
import socket, subprocess, time
real = subprocess.Popen
command = sys.argv[1]
modal_app.subprocess.Popen = lambda arguments: real([sys.executable, "-c", command])
started = time.monotonic()
try:
    modal_app.serve_model()
    error = None
except RuntimeError as caught:
    error = str(caught)
print(json.dumps({"error": error, "stopped": stopped, "seconds": time.monotonic() - started}))
"""


def in_container(document, code, *arguments):
    result = subprocess.run(
        [sys.executable, "-c", CONTAINER + code, *arguments],
        env={**os.environ, "TEMPER_JOB_SPEC": document},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.splitlines()[-1])


def test_a_retried_job_reports_the_time_of_every_container(tmp_path):
    document = encode(render(make_plan(tmp_path, BATCH, "modal"), config().modal))
    assert in_container(document, RUN_JOB)["elapsed_seconds"] == 18060


def test_an_endpoint_that_dies_while_starting_ends_its_container(tmp_path):
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    now = datetime.now(UTC)
    plan = make_plan(tmp_path, {**SERVE, "port": port}, "modal", now=now)
    document = encode(render(plan, config().modal))
    listen = f"import socket, time\ns = socket.create_server(('127.0.0.1', {port}))\ntime.sleep(5)"
    with ThreadPoolExecutor(2) as pool:
        dead = pool.submit(in_container, document, SERVE_MODEL, "raise SystemExit(78)").result()
        alive = pool.submit(in_container, document, SERVE_MODEL, listen).result()
    assert dead["error"] == "the entrypoint exited with 78 before the server was up"
    assert (dead["stopped"], dead["seconds"] < 30) == ([1], True)
    assert (alive["error"], alive["stopped"]) == (None, [])
