"""Event order, bounded shutdown and honest exit reasons."""

import http.client
import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fake_hub import FakeHub
from support import BATCH, make_plan
from temper_cloud import entrypoint
from temper_cloud.entrypoint import HardwareError, execute, inspect_container, parse_activity
from temper_cloud.environment import container_environment, job_document
from temper_cloud.exits import DONE, HARDWARE, INTERRUPTED, LIMIT_REACHED
from temper_cloud.records import HubRecords, LocalRecords, open_records
from temper_cloud.supervisor import EventLog, Limits, Supervisor

PRELUDE = "import os, signal, sys, time\n"
FINISH = PRELUDE + "print('working', flush=True)"
FAIL = PRELUDE + "sys.exit(3)"
HANG = (
    PRELUDE
    + "signal.signal(signal.SIGTERM, signal.SIG_IGN)\nprint('up', flush=True)\ntime.sleep(60)"
)
SAVE = PRELUDE + (
    "def save(*_):\n"
    "    print('saved', flush=True)\n"
    "    sys.exit(75)\n"
    "signal.signal(signal.SIGTERM, save)\n"
    "print('up', flush=True)\n"
    "time.sleep(60)"
)
SELF_KILL = PRELUDE + "os.kill(os.getpid(), signal.SIGKILL)"
FAST = Limits(work_seconds=30, save_seconds=5, preempt_seconds=5, poll_seconds=0.01)


def supervise(code, limits=FAST, *, when_up=None, **options):
    events, lines = EventLog(), []
    supervisor = Supervisor(
        [sys.executable, "-c", code], os.environ, limits, events, echo=lines.append, **options
    )
    if when_up:

        def wait():
            while "up" not in lines:
                time.sleep(0.005)
            when_up(supervisor)

        threading.Thread(target=wait, daemon=True).start()
    outcome = supervisor.run()
    return outcome, [event["event"] for event in events.events], lines


def preempt(supervisor):
    supervisor.handle_signal(signal.SIGTERM)


def test_clean_exit():
    outcome, events, lines = supervise(FINISH)
    assert (outcome.reason, outcome.exit_code, outcome.child_exit) == ("completed", DONE, 0)
    assert events == ["start", "exit"]
    assert lines == ["working"]


def test_failure_keeps_the_childs_code():
    outcome, _, _ = supervise(FAIL)
    assert (outcome.reason, outcome.exit_code, outcome.retryable) == ("failed", 3, False)


def test_a_killed_child_reports_its_signal():
    outcome, _, _ = supervise(SELF_KILL)
    assert (outcome.reason, outcome.exit_code, outcome.child_exit) == ("failed", 137, -9)


def test_a_missing_command_is_a_failure():
    outcome = Supervisor(["/no/such/program"], {}, FAST, EventLog()).run()
    assert (outcome.reason, outcome.exit_code) == ("failed", 127)


def test_preemption_saves_and_is_retryable():
    outcome, events, lines = supervise(SAVE, when_up=preempt)
    assert (outcome.reason, outcome.exit_code, outcome.retryable) == (
        "preempted",
        INTERRUPTED,
        True,
    )
    assert events == ["start", "signal", "save_request", "exit"]
    assert lines == ["up", "saved"]
    assert not outcome.killed


def test_a_child_that_ignores_the_signal_is_killed_after_the_grace_period():
    limits = replace(FAST, preempt_seconds=0.2)
    started = time.monotonic()
    outcome, events, _ = supervise(HANG, limits, when_up=preempt)
    assert events == ["start", "signal", "save_request", "kill", "exit"]
    assert (outcome.reason, outcome.killed, outcome.child_exit) == ("preempted", True, -9)
    assert time.monotonic() - started < 10


def test_crossing_the_deadline_asks_for_one_checkpoint():
    """A simulated clock runs past the 85-minute mark while the child is really running."""
    clock = SimpleNamespace(now=0.0)

    def sleep(seconds):
        clock.now += 60 if clock.now < 85 * 60 else seconds
        time.sleep(0.002)

    events, lines = EventLog(clock=lambda: clock.now), []
    ready = threading.Event()

    def echo(line):
        lines.append(line)
        ready.set()

    supervisor = Supervisor(
        [sys.executable, "-c", SAVE],
        os.environ,
        Limits(work_seconds=85 * 60, save_seconds=180, heartbeat_seconds=600, poll_seconds=0.01),
        events,
        echo=echo,
        sleep=lambda seconds: ready.wait(10) and sleep(seconds),
    )
    outcome = supervisor.run()
    names = [event["event"] for event in events.events]
    requests = [event for event in events.events if event["event"] == "save_request"]
    assert len(requests) == 1
    assert requests[0]["elapsed"] == 85 * 60
    assert names.count("heartbeat") == 8
    assert lines.count("saved") == 1
    assert (outcome.reason, outcome.exit_code) == ("limit", LIMIT_REACHED)
    assert not outcome.retryable, "running out of money must not trigger a retry"


def test_idle_servers_stop_and_probes_do_not_count():
    """The counters rise once. Later samples repeat, as they do when only probes arrive."""
    clock = SimpleNamespace(now=0.0)
    samples = iter([None, (False, 0.0), (True, 0.0), (False, 1.0)])
    last = (False, 1.0)

    def sleep(seconds):
        clock.now += 60
        time.sleep(0.002)

    events = EventLog(clock=lambda: clock.now)
    outcome = Supervisor(
        [sys.executable, "-c", PRELUDE + "time.sleep(60)"],
        os.environ,
        Limits(work_seconds=10**6, save_seconds=5, idle_seconds=900, heartbeat_seconds=10**6),
        events,
        kind="serve",
        activity=lambda: next(samples, last),
        sleep=sleep,
    ).run()
    assert (outcome.reason, outcome.exit_code) == ("idle", DONE)
    # Activity was last seen in the fourth sample, at 180 seconds.
    assert next(e["elapsed"] for e in events.events if e["event"] == "save_request") == 1080


def test_metrics_are_parsed_across_labels():
    text = (
        "# HELP vllm:num_requests_running n\n"
        'vllm:num_requests_running{model_name="m"} 2.0\n'
        'vllm:num_requests_waiting{model_name="m"} 0.0\n'
        'vllm:request_success_total{finished_reason="stop",model_name="m"} 5.0\n'
        'vllm:request_success_total{finished_reason="length",model_name="m"} 1.0\n'
        'http_requests_total{handler="/v1/models"} 99.0\n'
    )
    assert parse_activity(text) == (True, 6.0)


def test_a_busy_llama_server_is_not_taken_for_an_idle_one():
    text = (
        "# TYPE llamacpp:requests_processing gauge\n"
        "llamacpp:tokens_predicted_total 120\n"
        "llamacpp:requests_processing {}\n"
        "llamacpp:requests_deferred {}\n"
    )
    assert parse_activity(text.format(1, 0)) == (True, 120.0)
    assert parse_activity(text.format(0, 3)) == (True, 120.0)
    assert parse_activity(text.format(0, 0)) == (False, 120.0)
    # Unknown metrics say nothing about activity. The time limit still ends such a job.
    assert parse_activity("other_server_requests 4\n") is None


def test_the_metrics_probe_sends_the_key(monkeypatch):
    from temper_cloud import entrypoint

    asked = []

    def refuse(request, timeout):
        asked.append(request.headers.get("Authorization"))
        raise OSError("401")

    monkeypatch.setattr(entrypoint.urllib.request, "urlopen", refuse)
    assert entrypoint.server_activity(8000, "k" * 8)() is None
    assert entrypoint.server_activity(8000)() is None
    assert asked == ["Bearer " + "k" * 8, None]


@pytest.mark.parametrize(
    "reply", [http.client.IncompleteRead(b"vllm:num"), http.client.BadStatusLine("x"), b"\xff\xfe"]
)
def test_a_broken_metrics_reply_does_not_end_the_server(monkeypatch, reply):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *error):
            return None

        def read(self):
            if isinstance(reply, Exception):
                raise reply
            return reply

    monkeypatch.setattr(entrypoint.urllib.request, "urlopen", lambda request, timeout: Response())
    assert entrypoint.server_activity(8000)() is None


# The whole entrypoint


@pytest.fixture
def environment(tmp_path):
    def build(code, provider="local", **job):
        command = [sys.executable, "-c", code]
        plan = make_plan(
            tmp_path, {**BATCH, "command": command, **job}, provider, now=datetime.now(UTC)
        )
        return {
            **container_environment(plan),
            "PATH": os.environ["PATH"],
            "TEMPER_WORK_DIR": str(tmp_path / "work"),
            "TEMPER_RECORDS_DIR": str(tmp_path / "records"),
        }

    return build


def run(environment, **options):
    options.setdefault("limits_override", lambda limits: replace(limits, poll_seconds=0.01))
    events = EventLog()
    outcome = execute(environment, events=events, install_signals=False, **options)
    return outcome, events


def record(tmp_path, segment="a1", name="run.json"):
    return json.loads((tmp_path / "records/run-1/attempts" / segment / name).read_text("utf-8"))


def test_the_full_sequence_is_recorded(environment, tmp_path):
    stops = []
    outcome, events = run(environment(FINISH), stop_self=lambda: stops.append(1) or "stopped")
    names = [event["event"] for event in events.events]
    assert names == ["start", "exit", "upload", "upload_result", "stop"]
    assert stops == [1]
    for event in events.events:
        assert datetime.fromisoformat(event["utc"]).utcoffset() == timedelta(0)
    elapsed = [event["elapsed"] for event in events.events]
    assert elapsed == sorted(elapsed)
    saved = record(tmp_path)
    assert (saved["reason"], saved["exit_code"], saved["run_id"]) == ("completed", 0, "run-1")
    assert saved["training_identity"]
    assert "seed" in saved and "data_hash" in saved
    assert outcome.exit_code == DONE


@pytest.mark.parametrize(
    ("code", "reason", "exit_code"), [(FAIL, "failed", 3), (FINISH, "completed", 0)]
)
def test_cleanup_failures_never_hide_the_result(environment, code, reason, exit_code):
    class BrokenUpload(LocalRecords):
        def put(self, segment, files):
            if "run.json" in files:
                raise OSError("upload refused")
            super().put(segment, files)

    def broken_stop():
        raise RuntimeError("provider unavailable")

    values = environment(code)
    records = BrokenUpload(__import__("pathlib").Path(values["TEMPER_RECORDS_DIR"]), "run-1")
    outcome, events = run(values, records=records, stop_self=broken_stop)
    assert (outcome.reason, outcome.exit_code) == (reason, exit_code)
    assert outcome.cleanup_errors == [
        "upload: OSError: upload refused",
        "stop: RuntimeError: provider unavailable",
    ]
    assert [event["event"] for event in events.events][-1] == "stop"


def test_the_pod_is_stopped_even_when_nothing_can_start(environment):
    values = environment(FINISH)
    values.pop("TEMPER_RECORDS_DIR")
    values.pop("TEMPER_CKPT_REPO")
    stops = []
    outcome, _ = run(values, stop_self=lambda: stops.append(1) or "stopped")
    assert (outcome.reason, stops) == ("entrypoint_error", [1])
    assert outcome.exit_code != DONE


def test_secrets_never_reach_logs_or_records(environment, tmp_path, capsys):
    secret = "sentinel-value-77aa"
    leak = PRELUDE + "print('token is', os.environ['HF_TOKEN'], flush=True)"
    run({**environment(leak), "HF_TOKEN": secret})
    stored = [p.read_text("utf-8") for p in (tmp_path / "records").rglob("*") if p.is_file()]
    assert any("token is [redacted]" in text for text in stored)
    assert all(secret not in text for text in stored)
    assert secret not in capsys.readouterr().out


def test_a_restarted_container_gets_its_own_segment_and_less_time(environment, tmp_path):
    values = environment(FINISH)
    seen = []

    def capture(limits):
        seen.append(limits.work_seconds)
        return replace(limits, poll_seconds=0.01)

    run(values, limits_override=capture)
    folder = tmp_path / "records/run-1/attempts/a1"
    document = json.loads((folder / "run.json").read_text("utf-8"))
    (folder / "run.json").write_text(json.dumps({**document, "elapsed_seconds": 1000}), "utf-8")
    run(values, limits_override=capture)
    assert record(tmp_path, "a1-r1")["segment"] == "a1-r1"
    assert seen[0] - seen[1] == pytest.approx(1000, abs=5)


def test_the_outcome_counts_what_evicted_containers_used(environment, tmp_path):
    values = environment(FINISH)
    first, _ = run(values)
    assert first.earlier_seconds == 0
    folder = tmp_path / "records/run-1/attempts/a1"
    document = json.loads((folder / "run.json").read_text("utf-8"))
    (folder / "run.json").write_text(json.dumps({**document, "elapsed_seconds": 1000}), "utf-8")
    second, _ = run(values)
    assert second.earlier_seconds == 1000
    assert record(tmp_path, "a1-r1")["elapsed_seconds"] < 1000, "a segment records its own time"


def test_a_retry_cannot_reset_an_exhausted_budget(environment, tmp_path):
    values = environment(PRELUDE + "print('must not run')")
    earlier = LocalRecords(tmp_path / "records", "run-1")
    started = (datetime.now(UTC) - timedelta(hours=2)).isoformat()
    earlier.put("a1", {"started.json": json.dumps({"started_at": started}).encode()})
    outcome, events = run(values)
    assert (outcome.reason, outcome.exit_code, outcome.child_exit) == ("limit", LIMIT_REACHED, None)
    assert "start" not in [event["event"] for event in events.events]


@pytest.mark.parametrize("name", ["SIGTERM", "SIGINT", "SIGUSR1"])
def test_every_eviction_signal_leads_to_a_save(environment, tmp_path, name):
    """The real process receives a real signal, as it does when a provider evicts it."""
    process = subprocess.Popen(
        [sys.executable, "-m", "temper_cloud.entrypoint"],
        env=environment(SAVE),
        stdout=subprocess.PIPE,
        text=True,
    )
    lines = []
    for line in process.stdout:
        lines.append(line.strip())
        if lines[-1] == "up":
            process.send_signal(getattr(signal, name))
    assert process.wait(timeout=30) == INTERRUPTED
    assert "saved" in lines
    assert record(tmp_path)["reason"] == "preempted"


def test_records_are_immutable(tmp_path):
    records = LocalRecords(tmp_path, "r")
    records.put("a1", {"run.json": b"{}"})
    with pytest.raises(FileExistsError):
        records.put("a1", {"run.json": b"{}"})


def test_hub_records_share_the_run_branch():
    hub = FakeHub()
    records = HubRecords("example/temper-ckpt", "r", api=hub, sleep=lambda seconds: None)
    assert records.segments("a1") == {}
    hub.fail_commits = [OSError("flaky")]
    records.put("a1", {"started.json": b'{"x": 1}', "output.log": b"log"})
    records.put("a10", {"started.json": b"{}"})
    assert records.segments("a1") == {"a1": {"started.json": {"x": 1}}}
    assert "run/r" in hub.branches
    with pytest.raises(FileExistsError, match="immutable"):
        records.put("a1", {"started.json": b'{"x": 2}'})


def test_records_need_a_private_repository(monkeypatch):
    hub = FakeHub()
    monkeypatch.setattr("huggingface_hub.HfApi", lambda: hub)
    environment = {"TEMPER_CKPT_REPO": "example/temper-ckpt"}
    open_records(environment, "r").put("a1", {"started.json": b"{}"})
    hub.private = False
    with pytest.raises(RuntimeError, match="example/temper-ckpt is public"):
        open_records(environment, "r")


def test_a_key_printed_over_several_lines_never_reaches_the_log(tmp_path):
    code = (
        "print('before')\n"
        "print('-----BEGIN RSA PRIVATE ' + 'KEY-----\\nMIIEowIBAAKCAQEA\\nq83vEjRWeJA=')\n"
        "print('-----END RSA PRIVATE ' + 'KEY----- after')"
    )
    _, _, lines = supervise(code, log_path=tmp_path / "output.log")
    masked = ["before", "[redacted]", "[redacted]", "[redacted]", "[redacted] after"]
    assert lines == masked
    assert (tmp_path / "output.log").read_text("utf-8").splitlines() == masked


# Hardware checks

IMAGE = {"code_sha": "c" * 40, "lock_sha256": "e" * 64, "versions": {"torch": "2.14.0"}}
L40S = {"name": "NVIDIA L40S", "memory_total_mib": "46068", "memory_free_mib": "45000"}


def inspect(monkeypatch, tmp_path, *, gpus=(L40S,), image=IMAGE, torch="2.14.0", job=BATCH):
    monkeypatch.setattr(entrypoint, "query_gpus", lambda: list(gpus))
    monkeypatch.setattr(entrypoint, "installed_versions", lambda: {"torch": torch})
    path = tmp_path / "image.json"
    if image is not None:
        path.write_text(json.dumps(image), "utf-8")
    return inspect_container(job_document(make_plan(tmp_path, job)), path)


def test_a_matching_container_is_accepted(monkeypatch, tmp_path):
    assert inspect(monkeypatch, tmp_path)["gpus"] == [L40S]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"image": None}, "not a Temper image"),
        ({"image": {**IMAGE, "lock_sha256": "f" * 64}}, "image lock_sha256"),
        ({"torch": "2.13.0"}, "installed packages differ"),
        ({"gpus": ()}, "expected one GPU"),
        ({"gpus": ({**L40S, "memory_total_mib": "24000"},)}, "less than 48 GB"),
        ({"gpus": ({**L40S, "name": "NVIDIA RTX A6000"},)}, "does not support FP8"),
    ],
)
def test_a_mismatched_container_fails_fast(monkeypatch, tmp_path, changes, message):
    with pytest.raises(HardwareError, match=message):
        inspect(monkeypatch, tmp_path, **changes)


def test_ampere_is_accepted_when_the_job_allows_it(monkeypatch, tmp_path):
    a40 = {**L40S, "name": "NVIDIA A40"}
    assert inspect(monkeypatch, tmp_path, gpus=(a40,), job={**BATCH, "gpu": "48gb-any"})


def test_a_rejected_container_still_records_and_stops(environment, monkeypatch, tmp_path):
    monkeypatch.setattr(entrypoint, "query_gpus", lambda: [])
    stops = []
    outcome, _ = run(environment(FINISH, "runpod"), stop_self=lambda: stops.append(1) or "ok")
    assert (outcome.reason, outcome.exit_code, stops) == ("container_rejected", HARDWARE, [1])
    assert record(tmp_path)["reason"] == "container_rejected"
