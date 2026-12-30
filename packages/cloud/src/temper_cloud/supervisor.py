"""Runs one workload under a deadline, an idle limit and termination signals."""

import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .exits import DONE, INTERRUPTED, LIMIT_REACHED, PLANNED_STOP
from .redact import Redactor

ActivityProbe = Callable[[], tuple[bool, float] | None]


@dataclass(frozen=True)
class Limits:
    work_seconds: float  # ask for a checkpoint once this much time has passed
    save_seconds: float  # how long a save may take after a limit is reached
    preempt_seconds: float = 25.0  # how long it may take when the provider is evicting us
    idle_seconds: float | None = None
    heartbeat_seconds: float = 60.0
    poll_seconds: float = 0.5


@dataclass
class Outcome:
    """Why the workload ended. Cleanup failures are added later and never replace the reason."""

    reason: str
    exit_code: int
    child_exit: int | None
    killed: bool = False
    elapsed_seconds: float = 0.0
    earlier_seconds: float = 0.0  # what evicted containers of the same attempt used before
    cleanup_errors: list[str] = field(default_factory=list)

    @property
    def retryable(self) -> bool:
        return self.exit_code == INTERRUPTED


class EventLog:
    """Ordered events with UTC time and monotonic seconds since the container started."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        utcnow: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.clock = clock
        self._utcnow = utcnow
        self._origin = clock()
        self.events: list[dict[str, Any]] = []

    @property
    def elapsed(self) -> float:
        return self.clock() - self._origin

    def add(self, event: str, **detail: Any) -> None:
        self.events.append(
            {
                "event": event,
                "utc": self._utcnow().isoformat(),
                "elapsed": round(self.elapsed, 3),
                **detail,
            }
        )


class Supervisor:
    def __init__(
        self,
        argv: list[str],
        environment: Mapping[str, str],
        limits: Limits,
        events: EventLog,
        *,
        kind: str = "batch",
        log_path: Path | None = None,
        redactor: Redactor | None = None,
        activity: ActivityProbe | None = None,
        echo: Callable[[str], None] = lambda line: print(line, flush=True),
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._argv = argv
        self._environment = dict(environment)
        self._limits = limits
        self._events = events
        self._kind = kind
        self._log_path = log_path
        self._redactor = redactor or Redactor()
        self._activity = activity
        self._echo = echo
        self._sleep = sleep
        self._signalled: str | None = None
        self._seen_activity: float | None = None
        self._last_active: float | None = None

    def handle_signal(self, signum: int, frame: object = None) -> None:
        """Signal handler. Only records the request; the loop acts on it."""
        self._signalled = self._signalled or signal.Signals(signum).name

    def run(self) -> Outcome:
        try:
            child = subprocess.Popen(
                self._argv,
                env=self._environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as error:
            self._events.add("start_failed", error=type(error).__name__)
            return Outcome("failed", 127, None, elapsed_seconds=self._events.elapsed)
        self._events.add("start", pid=child.pid)
        reader = threading.Thread(target=self._copy_output, args=(child,), daemon=True)
        reader.start()
        reason, killed = None, False
        try:
            reason = self._watch(child)
            if reason:
                killed = self._shut_down(child, reason)
        finally:
            if child.poll() is None:
                self._kill(child)
                killed = True
            code = child.wait()
            # A grandchild may still hold the pipe open. Do not wait for it forever.
            reader.join(timeout=5)
        return self._outcome(reason, code, killed)

    def _copy_output(self, child: subprocess.Popen) -> None:
        assert child.stdout is not None
        log = open(self._log_path, "a", encoding="utf-8") if self._log_path else None
        clean = self._redactor.lines()
        try:
            for raw in child.stdout:
                line = clean(raw.decode("utf-8", "replace").rstrip("\n"))
                self._echo(line)
                if log:
                    log.write(line + "\n")
                    log.flush()
        finally:
            if log:
                log.close()

    def _watch(self, child: subprocess.Popen) -> str | None:
        """Wait for the child. Returns a reason when the supervisor must end it."""
        next_heartbeat = self._events.elapsed + self._limits.heartbeat_seconds
        while child.poll() is None:
            if self._signalled:
                self._events.add("signal", name=self._signalled)
                return "preempted"
            elapsed = self._events.elapsed
            if elapsed >= self._limits.work_seconds:
                return "limit"
            if self._is_idle(elapsed):
                return "idle"
            if elapsed >= next_heartbeat:
                self._events.add("heartbeat")
                next_heartbeat = elapsed + self._limits.heartbeat_seconds
            self._sleep(self._limits.poll_seconds)
        return None

    def _is_idle(self, elapsed: float) -> bool:
        if self._activity is None or self._limits.idle_seconds is None:
            return False
        sample = self._activity()
        if sample is None:  # still loading, or briefly unreachable
            return False
        busy, completed = sample
        if self._last_active is None or busy or completed != self._seen_activity:
            self._last_active = elapsed
            self._seen_activity = completed
        return elapsed - self._last_active >= self._limits.idle_seconds

    def _shut_down(self, child: subprocess.Popen, reason: str) -> bool:
        """Ask once for a checkpoint, wait a bounded time, then kill. Returns True if killed."""
        limits = self._limits
        grace = limits.preempt_seconds if reason == "preempted" else limits.save_seconds
        self._events.add("save_request", reason=reason, grace_seconds=grace)
        child.terminate()
        deadline = self._events.elapsed + grace
        while child.poll() is None:
            if self._events.elapsed >= deadline:
                self._events.add("kill", waited_seconds=grace)
                self._kill(child)
                return True
            self._sleep(limits.poll_seconds)
        return False

    @staticmethod
    def _kill(child: subprocess.Popen) -> None:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            child.kill()

    def _outcome(self, reason: str | None, code: int, killed: bool) -> Outcome:
        if reason is None or (code == DONE and self._kind == "batch"):
            names = {DONE: "completed", INTERRUPTED: "interrupted", PLANNED_STOP: "planned_stop"}
            reason = names.get(code, "failed")
            exit_code = code if code >= 0 else 128 - code
        else:
            exit_code = {"preempted": INTERRUPTED, "limit": LIMIT_REACHED, "idle": DONE}[reason]
        self._events.add("exit", reason=reason, child_exit=code, killed=killed)
        return Outcome(reason, exit_code, code, killed, self._events.elapsed)
