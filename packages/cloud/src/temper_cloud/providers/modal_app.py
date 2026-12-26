"""The Modal app for one attempt, built from TEMPER_JOB_SPEC at import time.

Modal fixes the GPU, timeout and volume when a decorator runs. Each launch therefore imports this
module in its own interpreter, and the container imports it again with the same document.
"""

import json
import os
import subprocess
import sys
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
        "elapsed_seconds": outcome.elapsed_seconds,
        "cleanup_errors": outcome.cleanup_errors,
    }


def serve_model() -> None:
    if datetime.now(UTC) >= datetime.fromisoformat(DOCUMENT["stop_at"]):
        raise RuntimeError("this endpoint has passed its stop time")
    subprocess.Popen([sys.executable, "-m", "temper_cloud.entrypoint"])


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
