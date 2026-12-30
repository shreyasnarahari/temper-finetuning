"""Shared provider behaviour: errors, reconciliation and endpoint readiness."""

import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from ..readiness import NotReadyError, http_probe, wait_ready
from ..resolve import SubmissionPlan
from ..spec import Endpoint, JobState, served_model

TERMINAL: frozenset[str] = frozenset({"done", "failed", "stopped"})


class ProviderError(RuntimeError):
    """The provider refused or failed a request. A failed ``submit`` allocated nothing."""


class AuthError(ProviderError):
    """Credentials are missing or lack access."""


class CapacityError(ProviderError):
    """No candidate hardware could be placed."""


class UnknownSubmissionError(RuntimeError):
    """The request may have been accepted. Reconcile before trying again."""


class StopFailedError(RuntimeError):
    """The resource may still be running and billing."""


@dataclass(frozen=True)
class Status:
    """Normalized state plus whatever the provider actually said."""

    state: JobState
    detail: dict[str, Any] = field(default_factory=dict)


class BaseProvider(ABC):
    name: str
    ready_timeout: float = 1800.0
    ready_interval: float = 5.0
    poll_interval: float = 10.0
    submit_seconds: float = 60.0  # the longest that submit may take, with all its retries

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._clock = clock
        self._sleep = sleep

    @abstractmethod
    def render(self, plan: SubmissionPlan) -> dict[str, Any]:
        """The sanitized request. Must work without credentials."""

    @abstractmethod
    def create(self, plan: SubmissionPlan) -> str:
        """Allocate once and return a handle, or raise UnknownSubmissionError."""

    @abstractmethod
    def find(self, attempt_id: str) -> str | None:
        """Look up an allocation by attempt ID. None means nothing is running for it."""

    @abstractmethod
    def describe(self, handle: str) -> Status: ...

    @abstractmethod
    def logs(self, handle: str, follow: bool = False) -> Iterator[str]: ...

    @abstractmethod
    def request_stop(self, handle: str) -> None:
        """Ask the provider to stop. Stopping something already stopped must succeed."""

    @abstractmethod
    def base_url(self, handle: str, plan: SubmissionPlan) -> str: ...

    def live_attempts(self) -> dict[str, str]:
        """Everything running under our name prefix, as {attempt ID: provider's own ID}."""
        return {}

    def status(self, handle: str) -> JobState:
        return self.describe(handle).state

    def submit(self, plan: SubmissionPlan, *, attempts: int = 3, lookups: int = 3) -> str:
        """Allocate exactly once, even when a response is lost.

        A ProviderError from here means that nothing was allocated. Once one request may have been
        accepted, a later failure cannot prove that, so it is reported as unknown.
        """
        unclear: UnknownSubmissionError | None = None
        for _ in range(attempts):
            try:
                return self.create(plan)
            except UnknownSubmissionError as error:
                unclear = error
            except ProviderError as error:
                if unclear is None:
                    raise
                raise UnknownSubmissionError(f"{unclear}; the retry failed: {error}") from error
            for lookup in range(lookups):
                try:
                    handle = self.find(plan.job.attempt_id)
                except ProviderError as error:
                    message = f"{unclear}; looking for the job failed: {error}"
                    raise UnknownSubmissionError(message) from error
                if handle is not None:
                    return handle
                self._sleep(2.0 * (lookup + 1))
        assert unclear is not None
        raise unclear

    def serve(
        self,
        plan: SubmissionPlan,
        *,
        api_key: str | None = None,
        on_handle: Callable[[str], None] = lambda handle: None,
    ) -> Endpoint:
        """Deploy, wait for the requested model and return its URL, or tear everything down."""
        model = served_model(plan.job.command)
        handle = self.submit(plan)
        on_handle(handle)
        try:
            url = self.base_url(handle, plan)
            wait_ready(
                http_probe(url, api_key),
                model,
                timeout=self.ready_timeout,
                interval=self.ready_interval,
                clock=self._clock,
                sleep=self._sleep,
                still_alive=lambda: self.status(handle) not in TERMINAL,
            )
        except BaseException as error:
            try:
                self.stop(handle)
            except (StopFailedError, ProviderError) as stop_error:
                raise StopFailedError(f"{stop_error}; serving failed with: {error}") from error
            raise
        return Endpoint(provider=self.name, base_url=url, model=model, handle=handle)

    def watch(self, handle: str, echo: Callable[[str], None]) -> Status:
        """Follow a job to its end. The provider's status decides when it is over, not the logs."""

        def copy_logs() -> None:
            try:
                for line in self.logs(handle, follow=True):
                    echo(line)
            except Exception as error:
                echo(f"log stream ended early ({type(error).__name__}); still watching the job")

        reader: threading.Thread | None = None
        while True:
            status = self.describe(handle)
            if reader is None and status.state != "queued":
                reader = threading.Thread(target=copy_logs, daemon=True)
                reader.start()
            if status.state in TERMINAL:
                if reader:
                    reader.join(timeout=10)
                return status
            self._sleep(self.poll_interval)

    def stop(self, handle: str, *, timeout: float = 120.0) -> None:
        """Stop and confirm a terminal state with the provider."""
        if self.status(handle) in TERMINAL:
            return
        self.request_stop(handle)
        deadline = self._clock() + timeout
        while True:
            status = self.describe(handle)
            if status.state in TERMINAL:
                return
            if self._clock() > deadline:
                raise StopFailedError(f"{handle} is still {status.state}: {status.detail}")
            self._sleep(min(2.0, self.poll_interval))


__all__ = [
    "TERMINAL",
    "AuthError",
    "BaseProvider",
    "CapacityError",
    "NotReadyError",
    "ProviderError",
    "Status",
    "StopFailedError",
    "UnknownSubmissionError",
]
