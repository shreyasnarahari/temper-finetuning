"""Start a run from a checkpoint that another run selected."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .checkpoint import MANIFEST, Restored, step_dir, verify_directory
from .config import ConfigError, ParentAdapter, RunConfig
from .models import load_model
from .scratch.lora import Match
from .store import CheckpointStore

WEIGHTS = "adapter_model.safetensors"
Loaded = tuple[Any, list[Match]]
Loader = Callable[[RunConfig], Loaded]


def fetch_checkpoint(
    store: CheckpointStore, step: int, revision: str, destination: Path
) -> Restored:
    """One checkpoint at the exact revision that was selected, checked file by file."""
    prefix = step_dir(step)
    manifest = json.loads(store.read_bytes(f"{prefix}/{MANIFEST}", revision))
    if manifest["global_step"] != step:
        raise ConfigError(f"{prefix} holds step {manifest['global_step']}")
    store.download(f"{prefix}/", destination, revision)
    verify_directory(destination / prefix, manifest)
    return Restored(destination / prefix, manifest, revision)


def fetch_parent(parent: ParentAdapter, store: CheckpointStore, destination: Path) -> Path:
    """The directory of the pinned parent. Refuses any other adapter."""
    step, revision, expected = parent.pinned()
    found = fetch_checkpoint(store, step, revision, destination)
    actual = found.manifest["files"][WEIGHTS]["sha256"]
    if actual != expected:
        raise ConfigError(f"the adapter of {parent.run} is {actual}, not {expected}")
    return found.directory


def copy_adapter(model: nn.Module, weights: Path) -> int:
    """Overwrite the fresh adapter with stored weights. Every tensor must find its place."""
    from safetensors.torch import load_file

    stored = load_file(weights)
    trainable = {
        name.replace(".default.", "."): parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    if stored.keys() != trainable.keys():
        odd = sorted(stored.keys() ^ trainable.keys())
        raise ConfigError(f"{len(odd)} adapter tensors do not match, for example {odd[0]}")
    with torch.no_grad():
        for name, parameter in trainable.items():
            if stored[name].shape != parameter.shape:
                raise ConfigError(f"{name} has shape {tuple(stored[name].shape)}")
            parameter.copy_(stored[name].to(parameter))
    if not any(float(t.abs().max()) for name, t in stored.items() if ".lora_B." in name):
        raise ConfigError("the parent adapter is still zero, so it was never trained")
    return len(stored)


def continued(parent: Path, loader: Loader = load_model) -> Loader:
    """A loader whose adapter starts at the parent's weights instead of at zero."""

    def load(config: RunConfig) -> Loaded:
        settings = json.loads((parent / "adapter_config.json").read_text("utf-8"))
        shape = (settings["r"], settings["lora_alpha"])
        if shape != (config.adapter.rank, config.adapter.alpha):
            raise ConfigError(f"the parent adapter has rank and alpha {shape}")
        model, matches = loader(config)
        copy_adapter(model, parent / WEIGHTS)
        return model, matches

    return load


def adapter_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """A copy of all trainable tensors, for proving that something left them alone."""
    return {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def adapter_layers(model: nn.Module) -> list[Any]:
    from peft.tuners.tuners_utils import BaseTunerLayer

    return [module for module in model.modules() if isinstance(module, BaseTunerLayer)]


def adapters_enabled(model: nn.Module) -> bool:
    """True when every layer applies the trained adapter, False when none does."""
    layers = adapter_layers(model)
    if not layers:
        raise ConfigError("the model has no adapter")
    states = {(layer.disable_adapters, tuple(layer.active_adapters)) for layer in layers}
    disabled = {off for off, _ in states}
    if len(disabled) != 1 or (disabled == {False} and states != {(False, ("default",))}):
        raise ConfigError(f"the adapter layers disagree: {sorted(states)}")
    return not disabled.pop()
