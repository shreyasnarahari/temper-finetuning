"""Ten operations on services, deploys, flags and metrics."""

from typing import Any

from ...core.errors import ToolError
from ...core.state import World
from ...core.tool import ToolRegistry
from .schemas import DeployTarget, FlagRef, FlagValue, MetricQuery, NoArgs, ServiceRef

registry = ToolRegistry("ops")


def _service(world: World, service_id: str) -> dict[str, Any]:
    row = world.state["services"].get(service_id)
    if row is None:
        raise ToolError("not_found", field="service_id")
    return row


def _flag(world: World, key: str) -> dict[str, Any]:
    row = world.state["flags"].get(key)
    if row is not None:
        return row
    renamed = world.state["flag_renames"].get(key)
    if renamed is not None:
        raise ToolError("gone", field="key", renamed_to=renamed)
    raise ToolError("not_found", field="key")


@registry.tool()
def list_services(world: World, args: NoArgs) -> Any:
    """List every service with its ID, name, region and status."""
    fields = ("name", "region", "status")
    return [
        {"service_id": key, **{f: row[f] for f in fields}}
        for key, row in sorted(world.state["services"].items())
    ]


@registry.tool()
def get_service(world: World, args: ServiceRef) -> Any:
    """Get a service's name, region, owning team and feature flag key."""
    row = _service(world, args.service_id)
    return {
        "service_id": args.service_id,
        **{f: row[f] for f in ("name", "region", "team", "flag")},
    }


@registry.tool()
def get_deploy(world: World, args: ServiceRef) -> Any:
    """Get the version a service runs now and the last version that was healthy."""
    row = _service(world, args.service_id)
    fields = ("region", "current_version", "last_healthy_version")
    return {"service_id": args.service_id, **{f: row[f] for f in fields}}


@registry.tool()
def list_deploys(world: World, args: ServiceRef) -> Any:
    """List a service's recent deploys, oldest first, with their result."""
    _service(world, args.service_id)
    rows = world.state["deploys"][args.service_id]
    ordered = sorted(rows.items(), key=lambda item: int(item[0][1:]))
    return [{"version": int(key[1:]), **row} for key, row in ordered]


@registry.tool(mutates=True)
def rollback_deploy(world: World, args: DeployTarget) -> Any:
    """Return a service to an earlier healthy version from its recent deploys."""
    row = _service(world, args.service_id)
    deploy = world.state["deploys"][args.service_id].get(f"v{args.version}")
    if deploy is None:
        raise ToolError("precondition_failed", field="version", reason="version_not_retained")
    if args.version >= row["current_version"]:
        raise ToolError("precondition_failed", field="version", reason="not_an_earlier_version")
    if deploy["result"] != "healthy":
        raise ToolError("precondition_failed", field="version", reason="version_was_not_healthy")
    row.update(current_version=args.version, status="healthy", error_rate_pct=0.2)
    return {"service_id": args.service_id, "current_version": args.version, "status": "healthy"}


@registry.tool()
def get_flag(world: World, args: FlagRef) -> Any:
    """Get a feature flag's current value, its default and the service that uses it."""
    return {"key": args.key, **_flag(world, args.key)}


@registry.tool(mutates=True)
def set_flag(world: World, args: FlagValue) -> Any:
    """Turn a feature flag on or off."""
    row = _flag(world, args.key)
    row["enabled"] = args.enabled
    return {"key": args.key, "enabled": args.enabled}


@registry.tool()
def query_metric(world: World, args: MetricQuery) -> Any:
    """Read the newest values of one metric for a service."""
    _service(world, args.service_id)
    values = world.state["metrics"][args.service_id][args.metric]
    return {
        "service_id": args.service_id,
        "metric": args.metric,
        "values": values[-args.points :],
    }


@registry.tool()
def list_regions(world: World, args: NoArgs) -> Any:
    """List the regions in use and how many services run in each."""
    counts: dict[str, int] = {}
    for row in world.state["services"].values():
        counts[row["region"]] = counts.get(row["region"], 0) + 1
    return [{"region": region, "services": counts[region]} for region in sorted(counts)]


@registry.tool()
def get_health(world: World, args: ServiceRef) -> Any:
    """Get a service's health status and current error rate in percent."""
    row = _service(world, args.service_id)
    return {
        "service_id": args.service_id,
        "status": row["status"],
        "error_rate_pct": row["error_rate_pct"],
    }
