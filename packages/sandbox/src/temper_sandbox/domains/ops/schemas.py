from typing import Annotated, Literal

from pydantic import Field

from ...core.tool import NoArgs, ToolArgs

__all__ = ["DeployTarget", "FlagRef", "FlagValue", "MetricQuery", "NoArgs", "ServiceRef"]

Version = Annotated[int, Field(ge=1, le=100_000)]


class ServiceRef(ToolArgs):
    service_id: str = Field(min_length=1, description="Service ID, for example svc-checkout.")


class DeployTarget(ServiceRef):
    version: Version = Field(description="Version to return to.")


class FlagRef(ToolArgs):
    key: str = Field(min_length=1, description="Feature flag key.")


class FlagValue(FlagRef):
    enabled: bool


class MetricQuery(ServiceRef):
    metric: Literal["latency_ms", "error_rate_pct", "requests_per_s"]
    points: Annotated[int, Field(ge=1, le=6)] = Field(
        default=1, description="How many of the newest readings to return, oldest first."
    )
