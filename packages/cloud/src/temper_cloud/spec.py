"""Provider-neutral job description."""

import re
from decimal import Decimal
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator, model_validator

GpuClass = Literal["48gb-ada", "48gb-any"]  # ada supports FP8; any adds Ampere cards
ProviderName = Literal["runpod", "modal", "local"]
JobState = Literal["queued", "running", "done", "failed", "stopped"]

SECRET_NAME = re.compile(r"(TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|API_?KEY|PRIVATE_?KEY)", re.I)
SECRET_VALUE = re.compile(
    r"(hf_[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{16,}|github_pat_\w{16,}|rpa_[A-Za-z0-9]{16,}"
    r"|a[ks]-[A-Za-z0-9]{16,}|sk-[A-Za-z0-9_-]{16,}|-----BEGIN [A-Z ]*PRIVATE KEY)"
)
RESERVED_ENV = re.compile(r"^(TEMPER_|RUNPOD_|MODAL_|HF_HOME$)")
ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

Argument = Annotated[str, Field(min_length=1)]


def served_model(command: list[str]) -> str:
    """The model ID an OpenAI-compatible server will list for this command."""

    def option(name: str) -> str | None:
        for index, argument in enumerate(command):
            if argument == name and index + 1 < len(command):
                return command[index + 1]
            if argument.startswith(f"{name}="):
                return argument.split("=", 1)[1]
        return None

    named = option("--served-model-name") or option("--model")
    if named:
        return named
    if "serve" in command and command.index("serve") + 1 < len(command):
        positional = command[command.index("serve") + 1]
        if not positional.startswith("-"):
            return positional
    raise ValueError("the serve command names no model; add --served-model-name")


class CpuAllocation(BaseModel):
    """Explicit CPU-only shape, used by the M7 high-memory merge."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    vcpus: PositiveInt
    ram_gb: PositiveInt


class JobSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,47}$")
    kind: Literal["batch", "serve"]
    image: Literal["train", "serve"]
    command: list[Argument] = Field(min_length=1)
    gpu: GpuClass | None = "48gb-ada"
    cpu: CpuAllocation | None = None
    requires_fp8: bool = False
    # Files that a job writes besides its image. RunPod allocates it; Modal always gives 512 GB.
    disk_gb: int | None = Field(default=None, ge=10, le=500)
    max_hours: float = Field(default=6.0, gt=0, le=24, allow_inf_nan=False)
    max_cost_usd: Decimal | None = Field(default=Decimal(15), gt=0, allow_inf_nan=False)
    env: dict[str, str] = Field(default_factory=dict)
    secrets: list[str] = Field(default_factory=lambda: ["HF_TOKEN", "WANDB_API_KEY"])
    cache_dir: str = Field(default="/cache", pattern=r"^/[^\s]*$")
    port: int | None = Field(default=None, ge=1, le=65535)
    idle_minutes: PositiveInt = 15

    @model_validator(mode="before")
    @classmethod
    def _cpu_jobs_have_no_gpu(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("cpu") is not None:
            if data.get("gpu") is not None:
                raise ValueError("a cpu allocation uses zero GPUs; remove gpu")
            return {**data, "gpu": None}
        return data

    @field_validator("env")
    @classmethod
    def _env_holds_settings_only(cls, env: dict[str, str]) -> dict[str, str]:
        for name, value in env.items():
            if not ENV_NAME.match(name):
                raise ValueError(f"env name {name!r} is not a valid variable name")
            if RESERVED_ENV.match(name):
                raise ValueError(f"env.{name} is set by the launcher or belongs to one provider")
            if SECRET_NAME.search(name) or SECRET_VALUE.search(value):
                raise ValueError(f"env.{name} looks like a secret; list its name under secrets")
        return env

    @field_validator("secrets")
    @classmethod
    def _secrets_are_names(cls, secrets: list[str]) -> list[str]:
        for index, name in enumerate(secrets):
            if not ENV_NAME.match(name) or SECRET_VALUE.search(name):
                raise ValueError(f"secrets[{index}] must be a variable name, not a value")
        if len(set(secrets)) != len(secrets):
            raise ValueError("secrets lists a name twice")
        return secrets

    @field_validator("command")
    @classmethod
    def _command_holds_no_secret(cls, command: list[str]) -> list[str]:
        for index, argument in enumerate(command):
            if SECRET_VALUE.search(argument):
                raise ValueError(f"command[{index}] looks like a secret; pass it through secrets")
        return command

    @model_validator(mode="after")
    def _shape_is_consistent(self) -> "JobSpec":
        if self.gpu is None and self.cpu is None:
            raise ValueError("set gpu, or give an explicit cpu allocation")
        if self.kind == "serve" and self.port is None:
            raise ValueError("a serve job needs a port")
        if self.kind == "serve":
            served_model(self.command)  # the launcher waits for this model by name
        if self.kind == "batch" and self.port is not None:
            raise ValueError("a batch job cannot expose a port")
        if self.gpu == "48gb-any" and self.uses_fp8:
            raise ValueError("FP8 needs gpu: 48gb-ada; 48gb-any can land on an Ampere card")
        return self

    @property
    def uses_fp8(self) -> bool:
        return self.requires_fp8 or any("fp8" in argument.lower() for argument in self.command)


class Endpoint(BaseModel):
    provider: ProviderName
    base_url: str = Field(pattern=r"/v1$")
    model: str
    handle: str
