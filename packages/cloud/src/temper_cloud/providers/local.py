"""Subprocess provider for the CPU suite and for rehearsing a job before renting a GPU."""

import contextlib
import json
import os
import signal
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..environment import container_environment
from ..exits import DONE, STOPPED
from ..resolve import SubmissionPlan
from .base import BaseProvider, Status

PASSED_THROUGH = ("PATH", "HOME", "LANG", "TMPDIR", "SYSTEMROOT")


class LocalProvider(BaseProvider):
    name = "local"
    ready_timeout = 60.0
    ready_interval = 0.2
    poll_interval = 0.1

    def __init__(self, state_dir: Path, **options: Any) -> None:
        super().__init__(**options)
        self._root = state_dir / "local"

    def _directory(self, handle: str) -> Path:
        return self._root / "attempts" / handle

    def _environment(self, plan: SubmissionPlan) -> dict[str, str]:
        """Start from nothing, so a local run sees what a container would see."""
        directory = self._directory(plan.job.attempt_id)
        environment = {k: os.environ[k] for k in PASSED_THROUGH if k in os.environ}
        scripts = str(Path(sys.executable).parent)
        environment["PATH"] = os.pathsep.join([scripts, environment.get("PATH", "")])
        environment.update(container_environment(plan))
        environment.update(
            HF_HOME=str(directory / "cache" / "hf"),
            TEMPER_STORE_DIR=str(self._root / "store"),
            TEMPER_RECORDS_DIR=str(self._root / "records"),
            TEMPER_WORK_DIR=str(directory / "work"),
            PYTHONUNBUFFERED="1",
        )
        environment.pop("TEMPER_CKPT_REPO", None)
        for name in plan.job.secrets:
            if name in os.environ:
                environment[name] = os.environ[name]
        return environment

    def render(self, plan: SubmissionPlan) -> dict[str, Any]:
        return {
            "argv": ["python", "-m", "temper_cloud.entrypoint"],
            "env": container_environment(plan),
            "secrets": list(plan.job.secrets),
        }

    def create(self, plan: SubmissionPlan) -> str:
        handle = plan.job.attempt_id
        directory = self._directory(handle)
        directory.mkdir(parents=True)
        with open(directory / "output.log", "wb") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "temper_cloud.entrypoint"],
                env=self._environment(plan),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        identity = {"pid": process.pid, "started": _start_time(process.pid)}
        (directory / "process.json").write_text(json.dumps(identity), "utf-8")
        return handle

    def find(self, attempt_id: str) -> str | None:
        return attempt_id if (self._directory(attempt_id) / "process.json").exists() else None

    def _pid(self, handle: str) -> int | None:
        """The entrypoint's PID while it is alive. A reused PID has a different start time."""
        identity = json.loads((self._directory(handle) / "process.json").read_text("utf-8"))
        pid = identity["pid"]
        with contextlib.suppress(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)  # reap it when this process is the parent
        started = _start_time(pid)
        return pid if started is not None and started == identity["started"] else None

    def describe(self, handle: str) -> Status:
        directory = self._directory(handle)
        if not (directory / "process.json").exists():
            return Status("stopped", {"provider_status": "unknown handle"})
        alive = self._pid(handle)
        outcome = directory / "work" / "outcome.json"
        if alive is not None:
            return Status("running", {"pid": alive})
        if not outcome.exists():
            return Status("failed", {"provider_status": "the entrypoint left no outcome"})
        detail = json.loads(outcome.read_text("utf-8"))
        code = detail["exit_code"]
        if code == DONE:
            return Status("done", detail)
        return Status("stopped" if code in STOPPED else "failed", detail)

    def request_stop(self, handle: str) -> None:
        pid = self._pid(handle)
        if pid is not None:
            os.kill(pid, signal.SIGTERM)

    def logs(self, handle: str, follow: bool = False) -> Iterator[str]:
        with open(
            self._directory(handle) / "output.log", encoding="utf-8", errors="replace"
        ) as log:
            pending = ""
            while True:
                finished = not follow or self._pid(handle) is None
                for chunk in log:
                    pending += chunk
                    if pending.endswith("\n"):
                        yield pending.rstrip("\n")
                        pending = ""
                if finished:
                    if pending:
                        yield pending
                    return
                self._sleep(0.1)

    def base_url(self, handle: str, plan: SubmissionPlan) -> str:
        return f"http://127.0.0.1:{plan.job.port}/v1"


def _start_time(pid: int) -> str | None:
    """Kernel start time of a live process, or None once it has exited."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text("utf-8").rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return None if fields[0] in ("Z", "X") else fields[19]
