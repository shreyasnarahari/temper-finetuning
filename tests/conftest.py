"""The default suite runs offline and without credentials."""

import os
import socket

import pytest

# The fixtures are tiny. One thread per worker avoids oversubscribing the machine under xdist.
os.environ.setdefault("OMP_NUM_THREADS", "1")

LOOPBACK = ("127.", "::1", "localhost")
CREDENTIALS = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "WANDB_API_KEY",
    "RUNPOD_API_KEY",
    "RUNPOD_POD_ID",
    "VLLM_API_KEY",
)


class NetworkBlockedError(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def offline(request, monkeypatch, tmp_path_factory):
    if request.node.get_closest_marker("live"):
        return
    real_connect = socket.socket.connect

    def connect(self, address):
        host = address[0] if isinstance(address, tuple) else ""
        if self.family != socket.AF_UNIX and not str(host).startswith(LOOPBACK):
            raise NetworkBlockedError(f"blocked outbound connection to {address}")
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    for name in list(os.environ):
        if name in CREDENTIALS or name.startswith(("TEMPER_", "MODAL_")):
            monkeypatch.delenv(name)
    # A developer's own Modal profile and Hub login must not leak into tests.
    empty = tmp_path_factory.mktemp("no-credentials")
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(empty / "modal.toml"))
    monkeypatch.setenv("HF_HOME", str(empty / "hf"))
