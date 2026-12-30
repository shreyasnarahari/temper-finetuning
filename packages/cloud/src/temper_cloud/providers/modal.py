"""Modal adapter. Every SDK or CLI call sits behind ModalGateway."""

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Protocol

from ..config import ModalSettings
from ..exits import DONE, STOPPED
from ..resolve import SubmissionPlan
from .base import AuthError, BaseProvider, ProviderError, Status, UnknownSubmissionError
from .modal_spec import APP_PREFIX, app_name, encode, render

DEPLOY_SECONDS = 1200
LIVE_STATES = ("deployed", "ephemeral", "initializing")


class Gateway(Protocol):
    def deploy(self, document: str) -> dict[str, str | None]: ...

    def apps(self) -> list[dict[str, str]]:
        """Apps as {name, state, tasks}."""
        ...

    def stop_app(self, name: str) -> None: ...

    def call_status(self, call_id: str) -> str:
        """Name of the Modal input status: PENDING, SUCCESS, FAILURE, TERMINATED, ..."""
        ...

    def call_result(self, call_id: str) -> dict[str, Any] | None:
        """What run_job returned, or None once Modal has dropped the result."""
        ...

    def logs(self, name: str, follow: bool) -> Iterator[str]: ...


@contextmanager
def _translated(action: str) -> Iterator[None]:
    """Turn the SDK's own errors into ours, so that callers handle one family."""
    import modal.exception

    try:
        yield
    except modal.exception.AuthError as error:
        raise AuthError(f"Modal rejected the credentials: {error}") from error
    except modal.exception.Error as error:
        raise ProviderError(f"modal {action}: {type(error).__name__}: {error}") from error


class ModalGateway:
    """Real Modal access. Credentials come from the profile or the environment."""

    @staticmethod
    def _cli(*arguments: str, timeout: float = 60) -> str:
        command = [sys.executable, "-m", "modal", *arguments]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as error:
            raise ProviderError(f"modal {arguments[0]} took more than {timeout:.0f}s") from error
        if result.returncode != 0:
            message = (result.stderr or result.stdout).strip().splitlines()[-3:]
            raise ProviderError(f"modal {arguments[0]} failed: {' '.join(message)}")
        return result.stdout

    def deploy(self, document: str) -> dict[str, str | None]:
        """Import modal_app in a new interpreter so its decorators see this document."""
        try:
            result = subprocess.run(
                [sys.executable, "-m", "temper_cloud.providers.modal_app"],
                env={**os.environ, "TEMPER_JOB_SPEC": document},
                capture_output=True,
                text=True,
                timeout=DEPLOY_SECONDS,
            )
        except subprocess.TimeoutExpired as error:
            raise UnknownSubmissionError("the Modal deployment timed out") from error
        if result.returncode != 0:
            tail = " ".join(result.stderr.strip().splitlines()[-3:])
            if "AuthError" in tail or "Token missing" in tail:
                raise AuthError(f"Modal rejected the credentials: {tail}")
            # The call may already have been spawned when the interpreter failed.
            raise UnknownSubmissionError(f"the Modal deployment failed: {tail}")
        return json.loads(result.stdout.strip().splitlines()[-1])

    def apps(self) -> list[dict[str, str]]:
        rows = json.loads(self._cli("app", "list", "--json"))
        normalized = []
        for row in rows:
            fields = {key.lower().replace(" ", "_"): str(value) for key, value in row.items()}
            normalized.append(
                {
                    "name": fields.get("description") or fields.get("name", ""),
                    "state": fields["state"],
                    "tasks": fields["tasks"],
                }
            )
        return normalized

    def stop_app(self, name: str) -> None:
        self._cli("app", "stop", name, "--yes")

    def call_status(self, call_id: str) -> str:
        import modal

        with _translated("call status"):
            graph = modal.FunctionCall.from_id(call_id).get_call_graph()
        return graph[0].status.name if graph else "PENDING"

    def call_result(self, call_id: str) -> dict[str, Any] | None:
        import modal

        with _translated("call result"):
            try:
                return modal.FunctionCall.from_id(call_id).get(timeout=30)
            except modal.exception.OutputExpiredError:
                return None

    def logs(self, name: str, follow: bool) -> Iterator[str]:
        command = [sys.executable, "-m", "modal", "app", "logs", name]
        command += ["-f"] if follow else ["--tail", "1000"]
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
            assert process.stdout is not None
            try:
                for line in process.stdout:
                    yield line.rstrip("\n")
            finally:
                process.terminate()


class ModalProvider(BaseProvider):
    """Handles look like temper-<attempt>/<function call ID>, or end in /serve for endpoints."""

    name = "modal"
    submit_seconds = 3 * DEPLOY_SECONDS + 600.0  # three deployments, and the lookups between them

    def __init__(
        self,
        settings: ModalSettings,
        *,
        gateway: Gateway | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(clock=clock, sleep=sleep)
        self._settings = settings
        self._gateway = gateway or ModalGateway()
        self._urls: dict[str, str] = {}

    def render(self, plan: SubmissionPlan) -> dict[str, Any]:
        return render(plan, self._settings)

    def create(self, plan: SubmissionPlan) -> str:
        name = app_name(plan.job.attempt_id)
        receipt = self._gateway.deploy(encode(render(plan, self._settings)))
        handle = f"{name}/{receipt['call_id'] or 'serve'}"
        if receipt["url"]:
            self._urls[handle] = receipt["url"]
        return handle

    def _state(self, name: str) -> dict[str, str] | None:
        """The live app if there is one, otherwise the newest record of it."""
        matches = [app for app in self._gateway.apps() if app["name"] == name]
        live = [app for app in matches if app["state"].startswith(LIVE_STATES)]
        return (live or matches or [None])[0]

    def find(self, attempt_id: str) -> str | None:
        """Clear an ambiguous deployment.

        Modal cannot say whether an app has a call whose ID was lost. Stopping the app cancels any
        such call, so a retry can never run beside it. That is why this never returns a handle.
        """
        name = app_name(attempt_id)
        app = self._state(name)
        if app is not None and app["state"].startswith(LIVE_STATES):
            self._gateway.stop_app(name)
        return None

    def confirmed_stopped(self, attempt_id: str) -> bool:
        """A missing app or a pending stop is insufficient evidence to release a reservation."""
        name = app_name(attempt_id)
        matches = [app for app in self._gateway.apps() if app["name"] == name]
        return bool(matches) and all(
            app["state"] == "stopped" and app["tasks"] == "0" for app in matches
        )

    def live_attempts(self) -> dict[str, str]:
        return {
            app["name"].removeprefix(APP_PREFIX): app["name"]
            for app in self._gateway.apps()
            if app["name"].startswith(APP_PREFIX) and app["state"].startswith(LIVE_STATES)
        }

    def describe(self, handle: str) -> Status:
        name, _, call_id = handle.partition("/")
        if call_id == "serve":
            app = self._state(name)
            detail = {"provider_status": app["state"] if app else "NOT_FOUND"}
            live = app is not None and app["state"].startswith(LIVE_STATES)
            return Status("running" if live else "stopped", detail)
        raw = self._gateway.call_status(call_id)
        detail: dict[str, Any] = {"provider_status": raw}
        if raw == "PENDING":
            app = self._state(name)
            if app is None or not app["state"].startswith(LIVE_STATES):
                return Status("stopped", {**detail, "app": app["state"] if app else "NOT_FOUND"})
            return Status("running" if int(app["tasks"]) > 0 else "queued", detail)
        if raw == "SUCCESS":
            result = self._gateway.call_result(call_id)
            if result is None:
                # It ended, but its exit code is gone. Without a run time it is charged up to now.
                return Status("stopped", {**detail, "result": "expired"})
            detail.update(result)
            code = result["exit_code"]
            if code == DONE:
                return Status("done", detail)
            return Status("stopped" if code in STOPPED else "failed", detail)
        return Status("stopped" if raw == "TERMINATED" else "failed", detail)

    def request_stop(self, handle: str) -> None:
        self._gateway.stop_app(handle.partition("/")[0])

    def logs(self, handle: str, follow: bool = False) -> Iterator[str]:
        return self._gateway.logs(handle.partition("/")[0], follow)

    def base_url(self, handle: str, plan: SubmissionPlan) -> str:
        return f"{self._urls[handle].rstrip('/')}/v1"
