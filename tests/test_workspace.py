"""The checkout installs and runs without credentials, a GPU or a particular directory."""

import json
import os
import socket
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pytest
from support import ROOT

MEMBERS = {
    "sandbox": ("temper-sandbox", "temper_sandbox"),
    "engine": ("temper-engine", "temper_engine"),
    "train": ("temper-train", "temper_train"),
    "evalkit": ("temper-eval", "temper_eval"),
    "cloud": ("temper-cloud", "temper_cloud"),
}
COMMANDS = ["temper-cloud", "temper-engine", "temper-train", "temper-eval"]
BIN = Path(sys.executable).parent


def run(arguments, cwd):
    clean = {"PATH": os.defpath, "HOME": str(cwd), "LANG": "C.UTF-8"}
    return subprocess.run(arguments, cwd=cwd, env=clean, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("folder", sorted(MEMBERS))
def test_member_is_installed_from_its_own_project(folder):
    distribution, _ = MEMBERS[folder]
    source = json.loads(metadata.distribution(distribution).read_text("direct_url.json"))
    assert source["url"] == (ROOT / "packages" / folder).as_uri()


def test_members_import_from_an_unrelated_directory(tmp_path):
    modules = [module for _, module in MEMBERS.values()]
    script = (
        "import importlib, json, sys\n"
        f"found = {{m: importlib.import_module(m).__file__ for m in {modules!r}}}\n"
        "print(json.dumps({'files': found, 'torch': 'torch' in sys.modules}))"
    )
    result = run([sys.executable, "-I", "-c", script], tmp_path)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    for file in report["files"].values():
        assert Path(file).is_relative_to(ROOT / "packages")
    assert not report["torch"]


@pytest.mark.parametrize("command", COMMANDS)
def test_help_needs_no_configuration(command, tmp_path):
    result = run([BIN / command, "--help"], tmp_path)
    assert result.returncode == 0, result.stderr
    assert "Usage" in result.stdout


@pytest.mark.parametrize(
    "stage",
    [
        "dpo --config configs/train/dpo_ministral3_14b.yaml",
        "grpo --config configs/train/grpo_gemma4_e4b.yaml",
    ],
)
def test_stages_refuse_to_start_without_a_selected_parent(stage, tmp_path):
    ids = ["--run-id", "r", "--attempt-id", "a", "--output-dir", str(tmp_path)]
    result = run([BIN / "temper-train", *stage.split(), *ids], ROOT)
    assert result.returncode == 2
    assert "is not pinned; M4 has to select one first" in result.stderr


def test_outbound_network_is_blocked():
    with (
        pytest.raises(RuntimeError, match="blocked outbound connection"),
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe,
    ):
        probe.connect(("192.0.2.1", 443))


@pytest.mark.parametrize("image", ["train", "serve"])
def test_docker_build_context_includes_installer(image):
    installer = "infra/docker/install_llama_cpp.py"
    dockerfile = (ROOT / f"infra/docker/{image}.Dockerfile").read_text()
    assert installer in dockerfile and (ROOT / installer).is_file()
    assert f"!{installer}" in (ROOT / ".dockerignore").read_text().splitlines()
