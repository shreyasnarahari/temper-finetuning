"""Launcher configuration and the qualified image manifest."""

import json
import re
from decimal import Decimal
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .spec import GpuClass, ProviderName

DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")


class ConfigError(RuntimeError):
    """The launcher configuration cannot support the requested action."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class HubRepos(_Section):
    checkpoints: str | None = None
    data: str | None = None


class Budget(_Section):
    max_cost_per_job_usd: Decimal = Field(default=Decimal(25), gt=0)
    monthly_cap_usd: Decimal = Field(default=Decimal(150), gt=0)


class RunPodSettings(_Section):
    registry_id: str | None = None
    network_volume_id: str | None = None
    data_center_ids: list[str] = Field(default_factory=list)
    container_disk_gb: int = Field(default=60, ge=10)


class ModalSettings(_Section):
    secret: str = "temper"
    volume: str = "temper-cache"
    registry_secret: str = "temper-registry"
    cores: int = Field(default=4, ge=1)
    memory_gib: int = Field(default=32, ge=1)


class CloudConfig(_Section):
    default_provider: ProviderName
    gpu_class: GpuClass = "48gb-ada"
    images: Path
    hub: HubRepos = HubRepos()
    budget: Budget = Budget()
    runpod: RunPodSettings = RunPodSettings()
    modal: ModalSettings = ModalSettings()


class ImageRecord(_Section):
    repository: str
    git_sha: str | None = None
    digest: str | None = None
    lock_sha256: str | None = None

    @property
    def reference(self) -> str:
        """Immutable reference when qualified, otherwise a visibly unusable placeholder."""
        if self.digest and DIGEST.match(self.digest):
            return f"{self.repository}@{self.digest}"
        return f"{self.repository}:unqualified"

    @property
    def qualified(self) -> bool:
        return bool(self.digest and DIGEST.match(self.digest) and self.git_sha and self.lock_sha256)


class ImageManifest(_Section):
    train: ImageRecord
    serve: ImageRecord

    def get(self, name: Literal["train", "serve"]) -> ImageRecord:
        return self.train if name == "train" else self.serve


def load_config(path: Path) -> CloudConfig:
    return CloudConfig.model_validate(yaml.safe_load(path.read_text("utf-8")))


def load_images(config: CloudConfig, root: Path) -> ImageManifest:
    return ImageManifest.model_validate(json.loads((root / config.images).read_text("utf-8")))
