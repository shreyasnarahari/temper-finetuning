"""Serve a trained adapter on its base with vLLM.

vLLM loads adapters from a local directory and skips a module it does not know with only a warning.
So the adapter is fetched at its pinned revision, checked byte by byte and put into a directory
whose name says what it is. The server lists that name, and clients compare it before they ask.
"""

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from temper_engine.remote import BranchStore, HubStore, LocalStore

WEIGHTS = "adapter_model.safetensors"
FILES = (WEIGHTS, "adapter_config.json")


class ServingError(ValueError):
    """The adapter cannot be served as configured."""


def open_run(run: str, environment: Mapping[str, str] = os.environ) -> BranchStore:
    """The checkpoints of one training run, as the trainer stored them."""
    if local := environment.get("TEMPER_STORE_DIR"):
        return LocalStore(Path(local), run)
    if repo := environment.get("TEMPER_CKPT_REPO"):
        return HubStore(repo, f"run/{run}")
    raise ServingError("set TEMPER_CKPT_REPO, or TEMPER_STORE_DIR for a local store")


def read_pins(config: Path) -> tuple[dict[str, Any], int]:
    """The parent checkpoint that a training config names, and its rank."""
    document = yaml.safe_load(config.read_text("utf-8"))
    parent = document["parent"]
    if missing := [k for k in ("step", "revision", "adapter_sha256") if parent.get(k) is None]:
        raise ServingError(f"{config} does not pin parent.{missing[0]}; M4 has to select one first")
    return parent, document["adapter"]["rank"]


def identity(parent: Mapping[str, Any]) -> str:
    return f"{parent['run']}@{parent['revision']}"


def fetch(parent: Mapping[str, Any], store: BranchStore, target: Path) -> Path:
    prefix = f"checkpoints/step-{parent['step']:06d}"
    revision = parent["revision"]
    listed = json.loads(store.read_bytes(f"{prefix}/manifest.json", revision))["files"]
    directory = target / identity(parent)
    directory.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        data = store.read_bytes(f"{prefix}/{name}", revision)
        if hashlib.sha256(data).hexdigest() != listed[name]["sha256"]:
            raise ServingError(f"{prefix}/{name} does not match its manifest")
        (directory / name).write_bytes(data)
    if listed[WEIGHTS]["sha256"] != parent["adapter_sha256"]:
        raise ServingError(f"the adapter of {parent['run']} is not the pinned one")
    return directory


def command(server: Sequence[str], name: str, directory: Path, rank: int) -> list[str]:
    """The base keeps a name of its own, so a request can never reach it by accident."""
    if any(argument.startswith(("--served-model-name", "--lora-modules")) for argument in server):
        raise ServingError("name the adapter before `--`; the base gets its name from it")
    module = json.dumps({"name": name, "path": str(directory)})
    options = ["--served-model-name", f"{name}-base", "--enable-lora", "--lora-modules", module]
    return [*server, *options, "--max-lora-rank", str(rank)]
