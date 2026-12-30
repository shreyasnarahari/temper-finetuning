"""First process in every container: check, run, record, shut down."""

import http.client
import json
import os
import re
import signal
import subprocess
import sys
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from .exits import DONE, HARDWARE, LIMIT_REACHED
from .money import charge
from .records import RecordStore, encode, open_records, segment_name
from .redact import Redactor
from .resolve import MARGIN_SECONDS
from .supervisor import ActivityProbe, EventLog, Limits, Outcome, Supervisor

IMAGE_FILE = Path("/opt/temper/image.json")
WATCHED = ("torch", "transformers", "trl", "peft", "unsloth", "vllm", "huggingface-hub")
# Containers are evicted with SIGTERM or SIGINT. Modal cancels a call with SIGUSR1.
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1)
FP8_GPUS = re.compile(r"\b(L40S?|RTX 6000 Ada)\b")


class HardwareError(RuntimeError):
    """The container does not match the job or the lock."""


def query_gpus() -> list[dict[str, str]]:
    fields = "name,memory.total,memory.free,driver_version"
    command = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return []
    names = ("name", "memory_total_mib", "memory_free_mib", "driver")
    rows = [line.split(",") for line in result.stdout.splitlines() if line.strip()]
    return [dict(zip(names, (v.strip() for v in row), strict=True)) for row in rows]


def installed_versions() -> dict[str, str]:
    found = {}
    for name in WATCHED:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def inspect_container(job: Mapping[str, Any], image_file: Path = IMAGE_FILE) -> dict[str, Any]:
    """Describe the container and fail fast when it cannot run the job."""
    image = json.loads(image_file.read_text("utf-8")) if image_file.exists() else None
    report = {
        "python": sys.version.split()[0],
        "versions": installed_versions(),
        "gpus": query_gpus() if job["gpu"] else [],
        "image": image,
    }
    if job["provider"] == "local":
        return report
    if image is None:
        raise HardwareError(f"{image_file} is missing; this is not a Temper image")
    for key in ("code_sha", "lock_sha256"):
        if job[key] and image.get(key) != job[key]:
            raise HardwareError(f"image {key} is {image.get(key)}, the job expects {job[key]}")
    drift = {
        name: (expected, report["versions"].get(name))
        for name, expected in image.get("versions", {}).items()
        if name in WATCHED and report["versions"].get(name) != expected
    }
    if drift:
        raise HardwareError(f"installed packages differ from the image manifest: {drift}")
    if job["gpu"]:
        if len(report["gpus"]) != 1:
            raise HardwareError(f"expected one GPU, found {len(report['gpus'])}")
        gpu = report["gpus"][0]
        if float(gpu["memory_total_mib"]) < 44_000:
            raise HardwareError(f"{gpu['name']} has less than 48 GB of memory")
        if (job["gpu"] == "48gb-ada" or job["requires_fp8"]) and not FP8_GPUS.search(gpu["name"]):
            raise HardwareError(f"{gpu['name']} does not support FP8")
    return report


_METRIC = re.compile(
    r"^(vllm:num_requests_running|vllm:num_requests_waiting|vllm:request_success_total"
    r"|llamacpp:requests_processing|llamacpp:requests_deferred|llamacpp:tokens_predicted_total)"
    r"(?:\{[^}]*\})?\s+(\S+)",
    re.M,
)
_COUNTERS = ("vllm:request_success_total", "llamacpp:tokens_predicted_total")


def parse_activity(text: str) -> tuple[bool, float] | None:
    """(requests in flight, work completed). Readiness probes do not appear in either.

    None for a server that reports neither, so that it is never taken for an idle one.
    """
    busy = completed = 0.0
    found = _METRIC.findall(text)
    for name, value in found:
        if name in _COUNTERS:
            completed += float(value)
        else:
            busy += float(value)
    return (busy > 0, completed) if found else None


def server_activity(port: int, api_key: str | None = None) -> ActivityProbe:
    """Works for vLLM and llama-server. The second one asks for the key here as well."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    request = urllib.request.Request(f"http://127.0.0.1:{port}/metrics", headers=headers)

    def probe() -> tuple[bool, float] | None:
        try:
            with urllib.request.urlopen(request, timeout=2) as response:
                return parse_activity(response.read().decode("utf-8"))
        except (OSError, http.client.HTTPException, ValueError):
            # Unreachable, cut off in the middle or garbled. None of these is the server's end.
            return None

    return probe


def used_seconds(segments: Mapping[str, Mapping[str, Any]], now: datetime) -> float:
    """Billable time that earlier containers of this attempt consumed.

    A segment without a final record was killed. Charge it until now, which is an upper bound.
    """
    total = 0.0
    for documents in segments.values():
        if "run.json" in documents:
            total += documents["run.json"]["elapsed_seconds"]
        elif "started.json" in documents:
            started = datetime.fromisoformat(documents["started.json"]["started_at"])
            total += max(0.0, (now - started).total_seconds())
    return total


def _child_environment(
    environment: Mapping[str, str], segment: str, output: Path
) -> dict[str, str]:
    child = {k: v for k, v in environment.items() if k not in ("TEMPER_JOB_SPEC", "RUNPOD_API_KEY")}
    child.update(TEMPER_ATTEMPT_ID=segment, TEMPER_OUTPUT_DIR=str(output))
    return child


def _read_progress(output: Path) -> dict[str, Any]:
    path = output / "progress.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def execute(
    environment: Mapping[str, str],
    *,
    records: RecordStore | None = None,
    stop_self: Callable[[], str] | None = None,
    install_signals: bool = True,
    image_file: Path = IMAGE_FILE,
    events: EventLog | None = None,
    limits_override: Callable[[Limits], Limits] = lambda limits: limits,
) -> Outcome:
    """Run the job described by TEMPER_JOB_SPEC and always finish with cleanup."""
    job = json.loads(environment["TEMPER_JOB_SPEC"])
    events = events or EventLog()
    redactor = Redactor.from_environment(environment, [*job["secrets"], "RUNPOD_API_KEY"])
    work = Path(environment.get("TEMPER_WORK_DIR", "/tmp/temper"))
    work.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(UTC)
    segment, container = job["attempt_id"], {}
    output = work / segment / "output"
    outcome: Outcome | None = None
    earlier_seconds = 0.0
    try:
        records = records or open_records(environment, job["run_id"])
        earlier = records.segments(job["attempt_id"])
        segment = segment_name(job["attempt_id"], len(earlier))
        output = work / segment / "output"
        output.mkdir(parents=True, exist_ok=True)
        reserve = job["limit_seconds"] - job["work_seconds"]
        until_stop = (datetime.fromisoformat(job["stop_at"]) - started_at).total_seconds()
        earlier_seconds = used_seconds(earlier, started_at)
        remaining = min(job["work_seconds"] - earlier_seconds, until_stop - reserve)
        if remaining <= 0:
            events.add("limit_already_reached", earlier_segments=sorted(earlier))
            outcome = Outcome("limit", LIMIT_REACHED, None)
        else:
            container = inspect_container(job, image_file)
            print(json.dumps({"container": container}, sort_keys=True), flush=True)
            started = {"segment": segment, "started_at": started_at.isoformat(), **_identity(job)}
            records.put(segment, {"started.json": encode({**started, "container": container})})
            limits = limits_override(
                Limits(
                    work_seconds=remaining,
                    save_seconds=max(1.0, reserve - MARGIN_SECONDS),
                    idle_seconds=job["idle_seconds"],
                )
            )
            supervisor = Supervisor(
                job["command"],
                _child_environment(environment, segment, output),
                limits,
                events,
                kind=job["kind"],
                log_path=output / "output.log",
                redactor=redactor,
                activity=server_activity(job["port"], environment.get("VLLM_API_KEY"))
                if job["kind"] == "serve"
                else None,
            )
            if install_signals:
                for signum in STOP_SIGNALS:
                    signal.signal(signum, supervisor.handle_signal)
            outcome = supervisor.run()
    except HardwareError as error:
        events.add("container_rejected", error=redactor.text(str(error)))
        outcome = Outcome("container_rejected", HARDWARE, None)
    except Exception as error:
        events.add("entrypoint_error", error=redactor.text(f"{type(error).__name__}: {error}"))
        outcome = outcome or Outcome("entrypoint_error", 1, None)
    finally:
        assert outcome is not None or sys.exc_info()[0] is not None
        if outcome is not None:
            outcome.earlier_seconds = earlier_seconds
            _finish(job, segment, outcome, events, records, output, container, started_at, redactor)
            _stop(outcome, events, stop_self, redactor)
            _write_outcome(work, outcome, events)
    return outcome


def _identity(job: Mapping[str, Any]) -> dict[str, Any]:
    keys = [
        "name",
        "kind",
        "run_id",
        "attempt_id",
        "provider",
        "image_ref",
        "code_sha",
        "lock_sha256",
        "training_identity",
        "seed",
        "data_hash",
        "rate_micro_usd_per_hour",
        "limited_by",
    ]
    return {key: job[key] for key in keys}


def _finish(
    job: Mapping[str, Any],
    segment: str,
    outcome: Outcome,
    events: EventLog,
    records: RecordStore | None,
    output: Path,
    container: Mapping[str, Any],
    started_at: datetime,
    redactor: Redactor,
) -> None:
    """Upload the immutable attempt record, the logs and whatever the workload wrote."""
    outcome.elapsed_seconds = events.elapsed
    try:
        if records is None:
            raise RuntimeError("no record store is available")
        progress = _read_progress(output)
        document = {
            **_identity(job),
            "segment": segment,
            "handle": os.environ.get("RUNPOD_POD_ID") or os.environ.get("MODAL_TASK_ID"),
            "container": container,
            "started_at": started_at.isoformat(),
            "ended_at": datetime.now(UTC).isoformat(),
            "elapsed_seconds": round(outcome.elapsed_seconds, 3),
            "estimated_micro_usd": charge(job["rate_micro_usd_per_hour"], outcome.elapsed_seconds),
            "reason": outcome.reason,
            "exit_code": outcome.exit_code,
            "child_exit": outcome.child_exit,
            "killed": outcome.killed,
            "parent": progress.get("parent_revision"),
            "last_step": progress.get("last_step"),
            "training": progress,
        }
        if progress.get("data_sha256"):
            document["data_hash"] = progress["data_sha256"]
        files: dict[str, Path | bytes] = {
            path.name: path for path in sorted(output.glob("*")) if path.is_file()
        }
        files["run.json"] = encode(document)
        events.add("upload", files=len(files))
        lines = [json.dumps(event, sort_keys=True) for event in events.events]
        files["events.jsonl"] = ("\n".join(lines) + "\n").encode("utf-8")
        records.put(segment, files)
        events.add("upload_result", ok=True)
    except Exception as error:
        message = redactor.text(f"upload: {type(error).__name__}: {error}")
        outcome.cleanup_errors.append(message)
        events.add("upload_result", ok=False, error=message)


def _stop(
    outcome: Outcome,
    events: EventLog,
    stop_self: Callable[[], str] | None,
    redactor: Redactor,
) -> None:
    """Release the hardware even when the upload failed."""
    if stop_self is None:
        events.add("stop", detail="the container exits")
        return
    try:
        events.add("stop", detail=stop_self())
    except Exception as error:
        message = redactor.text(f"stop: {type(error).__name__}: {error}")
        outcome.cleanup_errors.append(message)
        events.add("stop", error=message)


def _write_outcome(work: Path, outcome: Outcome, events: EventLog) -> None:
    document = {**asdict(outcome), "events": events.events}
    partial = work / ".outcome.json"
    partial.write_bytes(encode(document))
    partial.replace(work / "outcome.json")


def main() -> int:
    environment = dict(os.environ)
    stop_self = None
    if environment.get("TEMPER_PROVIDER") == "runpod":
        from .providers.runpod import stop_self as stop_pod

        def stop_self() -> str:
            return stop_pod(environment)

    outcome = execute(environment, stop_self=stop_self)
    summary = {"reason": outcome.reason, "exit_code": outcome.exit_code}
    if outcome.cleanup_errors:
        summary["cleanup_errors"] = outcome.cleanup_errors
    print(json.dumps({"outcome": summary}, sort_keys=True), flush=True)
    return outcome.exit_code or DONE


if __name__ == "__main__":
    sys.exit(main())
