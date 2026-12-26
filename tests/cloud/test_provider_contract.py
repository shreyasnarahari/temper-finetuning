"""One lifecycle contract, replayed against every adapter."""

import json
import sys

import httpx
import pytest
from fake_providers import KEY, FakeGateway, FakeRunPod
from support import BATCH, FakeTime, config, make_plan
from temper_cloud.exits import INTERRUPTED
from temper_cloud.providers.base import TERMINAL
from temper_cloud.providers.modal import ModalProvider
from temper_cloud.providers.runpod import RunPodProvider


class RunPodHarness:
    def __init__(self):
        self.api = FakeRunPod()
        time = FakeTime()
        self.provider = RunPodProvider(
            config().runpod,
            api_key=KEY,
            transport=httpx.MockTransport(self.api),
            clock=time.clock,
            sleep=time.sleep,
        )

    def move(self, handle, state):
        def exited(code):
            return {"status": "EXITED", "restarts": {"lastExitCode": code}}

        self.api.pods[handle].update(
            {
                "queued": {"status": "PROVISIONING"},
                "running": {"status": "RUNNING"},
                "done": exited(0),
                "failed": exited(1),
                "interrupted": exited(INTERRUPTED),
            }[state]
        )

    def lose_next_reply(self):
        self.api.create_faults = [httpx.ReadTimeout("lost")]

    def live(self):
        return [p for p in self.api.pods.values() if p["status"] not in ("EXITED", "TERMINATED")]

    def stop_requests(self):
        return sum(r.url.path.endswith("/action") for r in self.api.requests)


class ModalHarness:
    def __init__(self):
        self.api = FakeGateway()
        time = FakeTime()
        self.provider = ModalProvider(
            config().modal, gateway=self.api, clock=time.clock, sleep=time.sleep
        )

    def move(self, handle, state):
        name, call = handle.split("/")
        self.api.live[name]["tasks"] = "1" if state == "running" else "0"
        codes = {"done": 0, "failed": 1, "interrupted": INTERRUPTED}
        if state in codes:
            self.api.calls[call] = "SUCCESS"
            self.api.results[call] = {"exit_code": codes[state]}

    def lose_next_reply(self):
        self.api.lose_reply = 1

    def live(self):
        return [call for call, state in self.api.calls.items() if state == "PENDING"]

    def stop_requests(self):
        return len(self.api.stopped)


@pytest.fixture(params=[RunPodHarness, ModalHarness], ids=["runpod", "modal"])
def harness(request):
    return request.param()


@pytest.fixture
def plan(harness, tmp_path):
    return make_plan(tmp_path, provider=harness.provider.name)


@pytest.mark.parametrize(
    "steps",
    [
        [("queued", "queued"), ("running", "running"), ("done", "done")],
        [("queued", "queued"), ("failed", "failed")],
        [("running", "running"), ("interrupted", "stopped")],
    ],
    ids=["success", "failure", "interruption"],
)
def test_states_replay_in_order(harness, plan, steps):
    handle = harness.provider.submit(plan)
    for raw, expected in steps:
        harness.move(handle, raw)
        status = harness.provider.describe(handle)
        assert status.state == expected
        assert status.detail["provider_status"], "the provider's own word is kept"


@pytest.mark.parametrize("ending", ["done", "failed", "interrupted"])
def test_stop_after_a_terminal_state_sends_nothing(harness, plan, ending):
    handle = harness.provider.submit(plan)
    harness.move(handle, ending)
    before = harness.provider.status(handle)
    harness.provider.stop(handle)
    harness.provider.stop(handle)
    assert harness.stop_requests() == 0
    assert harness.provider.status(handle) == before


def test_stop_ends_in_a_terminal_state(harness, plan):
    handle = harness.provider.submit(plan)
    harness.move(handle, "running")
    harness.provider.stop(handle)
    assert harness.provider.status(handle) in TERMINAL


def test_a_lost_reply_leaves_one_allocation_and_a_usable_handle(harness, plan):
    harness.lose_next_reply()
    handle = harness.provider.submit(plan)
    assert len(harness.live()) == 1
    harness.provider.stop(handle)
    assert harness.live() == []


def test_live_attempts_lists_only_running_temper_jobs(harness, plan):
    handle = harness.provider.submit(plan)
    assert list(harness.provider.live_attempts()) == ["a1"]
    harness.provider.stop(handle)
    assert harness.provider.live_attempts() == {}


def test_watching_outlives_a_broken_log_stream(harness, plan, monkeypatch):
    handle = harness.provider.submit(plan)
    states = iter(["queued", "queued", "running", "running", "done"])
    describe, seen = harness.provider.describe, []

    def advance(handle):
        harness.move(handle, next(states))
        return describe(handle)

    def broken_logs(handle, follow=False):
        seen.append(describe(handle).state)
        yield "first line"
        raise httpx.ReadError("stream reset")

    monkeypatch.setattr(harness.provider, "describe", advance)
    monkeypatch.setattr(harness.provider, "logs", broken_logs)
    lines = []
    assert harness.provider.watch(handle, lines.append).state == "done"
    assert lines[0] == "first line"
    assert "log stream ended early" in lines[1]
    assert seen[0] != "queued", "logs are not requested before the job starts"


def test_rendering_needs_no_credentials_or_requests(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a dry run must not contact a provider")

    monkeypatch.setattr(httpx.Client, "request", refuse)
    for provider in (RunPodProvider(config().runpod), ModalProvider(config().modal, gateway=None)):
        payload = provider.render(make_plan(tmp_path, provider=provider.name))
        assert "HF_TOKEN" in json.dumps(payload)


@pytest.fixture
def local(tmp_path):
    from temper_cloud.providers.local import LocalProvider

    return LocalProvider(tmp_path / "state")


def local_plan(tmp_path, code):
    from datetime import UTC, datetime

    job = {**BATCH, "command": [sys.executable, "-c", code]}
    return make_plan(tmp_path, job, "local", now=datetime.now(UTC))


@pytest.mark.parametrize(
    ("code", "state", "exit_code"), [("", "done", 0), ("exit(5)", "failed", 5)]
)
def test_local_jobs_report_logs_and_exit_codes(local, tmp_path, code, state, exit_code):
    handle = local.submit(local_plan(tmp_path, f"print('hello', flush=True)\n{code}"))
    lines = list(local.logs(handle, follow=True))
    assert "hello" in lines
    status = local.describe(handle)
    assert (status.state, status.detail["exit_code"]) == (state, exit_code)


def test_local_jobs_forward_the_stop_signal_and_stop_twice(local, tmp_path):
    code = (
        "import signal, sys, time\n"
        "def save(*_):\n    print('saved', flush=True); sys.exit(75)\n"
        "signal.signal(signal.SIGTERM, save)\nprint('up', flush=True)\ntime.sleep(60)"
    )
    handle = local.submit(local_plan(tmp_path, code))
    for line in local.logs(handle, follow=True):
        if line == "up":
            local.stop(handle, timeout=20)
    local.stop(handle)
    assert "saved" in list(local.logs(handle))
    status = local.describe(handle)
    assert (status.state, status.detail["reason"]) == ("stopped", "preempted")


def test_local_jobs_do_not_inherit_the_shell(local, tmp_path, monkeypatch):
    monkeypatch.setenv("UNRELATED_SETTING", "leaks")
    code = "import json, os; print(json.dumps(dict(os.environ)))"
    handle = local.submit(local_plan(tmp_path, code))
    printed = next(line for line in local.logs(handle, follow=True) if "TEMPER_RUN_ID" in line)
    seen = json.loads(printed)
    assert "UNRELATED_SETTING" not in seen
    assert "TEMPER_JOB_SPEC" not in seen
    assert seen["HF_HOME"].startswith(str(tmp_path))
