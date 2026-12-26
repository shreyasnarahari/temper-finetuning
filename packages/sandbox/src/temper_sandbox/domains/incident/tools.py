"""Ten operations for responding to alerts."""

from typing import Any

from ...core.errors import ToolError
from ...core.state import World
from ...core.tool import ToolRegistry
from .schemas import (
    AlertFilter,
    AlertRef,
    LogQuery,
    Page,
    RunbookFilter,
    RunbookRun,
    TeamRef,
    TimelineEntry,
    TraceRef,
)

registry = ToolRegistry("incident")


def _alert(world: World, alert_id: str) -> dict[str, Any]:
    row = world.state["alerts"].get(alert_id)
    if row is None:
        raise ToolError("not_found", field="alert_id")
    return row


@registry.tool()
def list_alerts(world: World, args: AlertFilter) -> Any:
    """List alerts with their service, severity, status and trace."""
    fields = ("service", "severity", "status", "trace_id")
    return [
        {"alert_id": key, **{field: row[field] for field in fields}}
        for key, row in sorted(world.state["alerts"].items())
        if args.severity is None or row["severity"] == args.severity
    ]


@registry.tool()
def get_alert(world: World, args: AlertRef) -> Any:
    """Get one alert with its team, opening time and trace."""
    return {"alert_id": args.alert_id, **_alert(world, args.alert_id)}


@registry.tool()
def grep_logs(world: World, args: LogQuery) -> Any:
    """Find a service's log lines that contain a text, within a time window."""
    lines = world.state["logs"].get(args.service)
    if lines is None:
        raise ToolError("not_found", field="service")
    if args.start > args.end:
        raise ToolError("precondition_failed", field="start", reason="window_is_reversed")
    wanted = args.text.casefold()
    found = [
        line for line in lines if args.start <= line[:5] <= args.end and wanted in line.casefold()
    ]
    return {"service": args.service, "count": len(found), "lines": found}


@registry.tool()
def get_trace(world: World, args: TraceRef) -> Any:
    """Get the time spent in each component for one trace, in milliseconds."""
    row = world.state["traces"].get(args.trace_id)
    if row is None:
        rotated = world.state["rotated_traces"].get(args.trace_id)
        if rotated is not None:
            raise ToolError("gone", field="trace_id", rotated_to=rotated)
        raise ToolError("not_found", field="trace_id")
    return {"trace_id": args.trace_id, **row}


@registry.tool()
def list_runbooks(world: World, args: RunbookFilter) -> Any:
    """List active runbooks, optionally for one component."""
    return [
        {"runbook_id": key, **row}
        for key, row in sorted(world.state["runbooks"].items())
        if args.component is None or row["component"] == args.component
    ]


@registry.tool(mutates=True)
def run_runbook(world: World, args: RunbookRun) -> Any:
    """Run a runbook against an alert."""
    row = _alert(world, args.alert_id)
    if args.runbook_id not in world.state["runbooks"]:
        replacement = world.state["retired_runbooks"].get(args.runbook_id)
        if replacement is not None:
            raise ToolError("gone", field="runbook_id", replaced_by=replacement)
        raise ToolError("not_found", field="runbook_id")
    row["runbook"] = args.runbook_id
    action = world.state["runbooks"][args.runbook_id]["action"]
    return {"alert_id": args.alert_id, "runbook_id": args.runbook_id, "action": action}


@registry.tool()
def get_oncall(world: World, args: TeamRef) -> Any:
    """Get the primary and secondary person on call for a team."""
    row = world.state["rota"].get(args.team)
    if row is None:
        raise ToolError("not_found", field="team", teams=sorted(world.state["rota"]))
    return {"team": args.team, **row}


@registry.tool(mutates=True)
def page_oncall(world: World, args: Page) -> Any:
    """Page one person about an alert. This wakes them up."""
    _alert(world, args.alert_id)
    names = {name for row in world.state["rota"].values() for name in row.values()}
    if args.person not in names:
        raise ToolError("not_found", field="person")
    page_id = world.next_id("PG")
    world.state["pages"][page_id] = {
        "alert_id": args.alert_id,
        "person": args.person,
        "reason": args.reason,
    }
    return {"page_id": page_id}


@registry.tool(mutates=True)
def acknowledge(world: World, args: AlertRef) -> Any:
    """Acknowledge an open alert."""
    row = _alert(world, args.alert_id)
    if row["status"] != "open":
        raise ToolError("precondition_failed", field="alert_id", reason="already_acknowledged")
    row["status"] = "acknowledged"
    return {"alert_id": args.alert_id, "status": "acknowledged"}


@registry.tool(mutates=True)
def add_timeline_entry(world: World, args: TimelineEntry) -> Any:
    """Add an entry to an alert's timeline."""
    _alert(world, args.alert_id)
    entry_id = world.next_id("TL")
    world.state["timeline"][entry_id] = {"alert_id": args.alert_id, "text": args.text}
    return {"entry_id": entry_id}
