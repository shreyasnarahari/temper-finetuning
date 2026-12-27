"""Read-only readiness checks. Reports secret names, never values."""

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from .config import CloudConfig, ImageManifest
from .ledger import Ledger
from .prices import RUNPOD_GPU
from .providers import runpod
from .providers.base import AuthError, ProviderError


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


def _guard(name: str, check: Callable[[], str]) -> Check:
    try:
        return Check(name, True, check())
    except Exception as error:
        return Check(name, False, f"{type(error).__name__}: {error}")


def common(config: CloudConfig, images: ImageManifest) -> list[Check]:
    checks = [
        Check(f"image {name}", record.qualified, record.reference)
        for name, record in (("train", images.train), ("serve", images.serve))
    ]
    for name, repo in (("checkpoints", config.hub.checkpoints), ("data", config.hub.data)):
        checks.append(Check(f"hub {name}", bool(repo), repo or "not set in configs/cloud.yaml"))
    return checks


def hub_access(config: CloudConfig) -> Check:
    def check() -> str:
        from huggingface_hub import HfApi

        api = HfApi()
        repos = ((config.hub.checkpoints, "model"), (config.hub.data, "dataset"))
        for repo, kind in repos:
            if not repo:
                raise ProviderError("repository names are not configured")
            if not api.repo_info(repo_id=repo, repo_type=kind).private:
                raise ProviderError(f"{repo} is public")
        return "both repositories exist and are private"

    return _guard("hub access", check)


def check_runpod(config: CloudConfig, provider: runpod.RunPodProvider) -> list[Check]:
    if not os.environ.get(runpod.KEY_NAME):
        return [Check("credentials", False, f"{runpod.KEY_NAME} is not set")]

    def prices() -> str:
        catalog = {gpu["id"]: gpu for gpu in provider.catalog()}
        notes = []
        for name in runpod.ADA + runpod.AMPERE:
            entry = catalog.get(name)
            if entry is None:
                notes.append(f"{name}: not listed")
                continue
            listed = round(entry["price"]["secure"] * 1_000_000)
            if listed > RUNPOD_GPU[name]:
                raise ProviderError(f"{name} now costs more than prices.py says; refresh it")
            notes.append(f"{name}: {entry.get('availability', 'unknown')}")
        return ", ".join(notes)

    def registry() -> str:
        wanted = config.runpod.registry_id
        if not wanted:
            raise ProviderError("runpod.registry_id is not set")
        if wanted not in provider.registry_ids():
            raise ProviderError("the configured registry credential does not exist")
        return "credential exists"

    def secrets() -> str:
        missing = {"HF_TOKEN", "WANDB_API_KEY", "VLLM_API_KEY"} - set(provider.secret_names())
        if missing:
            raise ProviderError(f"missing secrets: {sorted(missing)}")
        return "HF_TOKEN, WANDB_API_KEY and VLLM_API_KEY exist"

    return [
        _guard("GPU availability and prices", prices),
        _guard("registry credential", registry),
        _guard("secrets", secrets),
    ]


def check_modal(config: CloudConfig) -> list[Check]:
    def credentials() -> str:
        import modal

        modal.Client.from_env().hello()
        return "accepted"

    def secret(name: str, keys: list[str]) -> Callable[[], str]:
        def check() -> str:
            import modal

            modal.Secret.from_name(name, required_keys=keys).hydrate()
            return f"{name} holds {', '.join(keys)}" if keys else f"{name} exists"

        return check

    settings = config.modal
    first = _guard("credentials", credentials)
    if not first.passed:
        return [first]
    return [
        first,
        _guard(
            "job secret", secret(settings.secret, ["HF_TOKEN", "WANDB_API_KEY", "VLLM_API_KEY"])
        ),
        _guard("registry secret", secret(settings.registry_secret, [])),
    ]


def check_local(state_dir: Path, environment: Mapping[str, str]) -> list[Check]:
    def ledger() -> str:
        Ledger(state_dir / "launches.sqlite").attempts()
        return f"{state_dir / 'launches.sqlite'} opens and locks"

    def trainer() -> str:
        import shutil
        import sys

        found = shutil.which("temper-train", path=str(Path(sys.executable).parent))
        if not found:
            raise ProviderError("temper-train is not installed next to this interpreter")
        return "temper-train is installed"

    return [_guard("ledger", ledger), _guard("workload commands", trainer)]


__all__ = ["AuthError", "Check", "check_local", "check_modal", "check_runpod", "common"]
