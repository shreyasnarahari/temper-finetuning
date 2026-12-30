"""The Modal app for one attempt, built from TEMPER_JOB_SPEC at import time.

Modal fixes the GPU, timeout and volume when a decorator runs. Each launch therefore imports this
module in its own interpreter, and the container imports it again with the same document.
"""

import json
import os
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from typing import Any

import modal

DOCUMENT = json.loads(os.environ["TEMPER_JOB_SPEC"])
SETTINGS = DOCUMENT["modal"]


def _options() -> dict[str, Any]:
    options = dict(SETTINGS["function"])
    options["cpu"] = tuple(options["cpu"])
    options["memory"] = tuple(options["memory"])
    if "retries" in options:
        options["retries"] = modal.Retries(**options["retries"])
    volume = SETTINGS["volume"]
    secret = SETTINGS["secret"]
    variables = {**SETTINGS["environment"], "TEMPER_JOB_SPEC": os.environ["TEMPER_JOB_SPEC"]}
    return {
        **options,
        "image": modal.Image.from_registry(
            DOCUMENT["image_ref"], secret=modal.Secret.from_name(SETTINGS["registry_secret"])
        ),
        "volumes": {volume["path"]: modal.Volume.from_name(volume["name"], create_if_missing=True)},
        "secrets": [
            modal.Secret.from_name(secret["name"], required_keys=secret["required_keys"]),
            modal.Secret.from_dict(variables),
        ],
        "include_source": False,  # the image already contains this package at a pinned commit
    }


app = modal.App(SETTINGS["app"])


class RunInterruptedError(RuntimeError):
    """Raised so that Modal retries the input. The next container resumes from the checkpoint."""


def run_job() -> dict[str, Any]:
    from temper_cloud.entrypoint import execute

    outcome = execute(dict(os.environ))
    if outcome.retryable:
        raise RunInterruptedError(outcome.reason)
    return {
        "reason": outcome.reason,
        "exit_code": outcome.exit_code,
        # Modal bills every container of this call, so the evicted ones count as well.
        "elapsed_seconds": outcome.earlier_seconds + outcome.elapsed_seconds,
        "cleanup_errors": outcome.cleanup_errors,
    }


def serve_model() -> None:
    if datetime.now(UTC) >= datetime.fromisoformat(DOCUMENT["stop_at"]):
        raise RuntimeError("this endpoint has passed its stop time")
    process = subprocess.Popen([sys.executable, "-m", "temper_cloud.entrypoint"])
    wait_for_port(process, DOCUMENT["port"], SETTINGS["function"]["startup_timeout"])


def wait_for_port(process: subprocess.Popen, port: int, timeout: float) -> None:
    """Return once the server listens. Modal alone would wait on after the process has died, and
    bill the GPU for it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        code = process.poll()
        if code is not None:
            stop_app()
            raise RuntimeError(f"the entrypoint exited with {code} before the server was up")
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return
        except OSError:
            time.sleep(1)
    stop_app()
    raise RuntimeError(f"the server did not listen on port {port} within {timeout:.0f}s")


def stop_app() -> None:
    """End the whole app. Otherwise the launcher's next probe starts another container, which fails
    in the same way. If Modal refuses this, the error that follows still ends the container."""
    try:
        modal.App.lookup(SETTINGS["app"]).stop()
    except Exception as error:
        print(f"could not stop the app: {type(error).__name__}: {error}", flush=True)


if DOCUMENT["kind"] == "batch":
    function = app.function(name="run_job", **_options())(run_job)
else:
    served = modal.web_server(
        DOCUMENT["port"], startup_timeout=SETTINGS["function"]["startup_timeout"]
    )(serve_model)
    function = app.function(name="serve_model", **_options())(
        modal.concurrent(max_inputs=64)(served)
    )


def deploy() -> dict[str, str | None]:
    """Deploy the app and start the batch call. Only a batch call allocates hardware here."""
    app.deploy()
    if DOCUMENT["kind"] == "batch":
        return {"call_id": function.spawn().object_id, "url": None}
    return {"call_id": None, "url": function.get_web_url()}


if __name__ == "__main__":
    print(json.dumps(deploy()))
