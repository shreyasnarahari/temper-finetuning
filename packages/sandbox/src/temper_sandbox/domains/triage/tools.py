"""Ten operations on a ticket queue."""

from typing import Any

from ...core.errors import ToolError
from ...core.state import World
from ...core.tool import ToolRegistry
from .schemas import (
    AgentFilter,
    Assignment,
    LabelChange,
    Merge,
    NewTicket,
    Note,
    PriorityChange,
    TicketRef,
    TicketSearch,
)

registry = ToolRegistry("triage")


def _ticket(world: World, ticket_id: str, field: str = "ticket_id") -> dict[str, Any]:
    row = world.state["tickets"].get(ticket_id)
    if row is None:
        raise ToolError("not_found", field=field)
    if row["status"] == "merged":
        raise ToolError("gone", field=field, merged_into=row["merged_into"])
    return row


def _view(ticket_id: str, row: dict[str, Any]) -> dict[str, Any]:
    fields = ("title", "product", "customer", "status", "priority", "owner")
    return {
        "ticket_id": ticket_id,
        **{field: row[field] for field in fields},
        "labels": sorted(row["labels"]),
        "notes": [row["notes"][key] for key in sorted(row["notes"])],
    }


@registry.tool()
def search_tickets(world: World, args: TicketSearch) -> Any:
    """Find tickets whose title contains every word of the query."""
    words = args.query.casefold().split()
    fields = ("title", "priority", "owner")
    return [
        {"ticket_id": key, **{field: row[field] for field in fields}}
        for key, row in sorted(world.state["tickets"].items())
        if row["status"] == args.status and all(word in row["title"].casefold() for word in words)
    ]


@registry.tool()
def get_ticket(world: World, args: TicketRef) -> Any:
    """Get one ticket with its customer, owner, labels and notes."""
    return _view(args.ticket_id, _ticket(world, args.ticket_id))


@registry.tool(mutates=True)
def create_ticket(world: World, args: NewTicket) -> Any:
    """Open a new unassigned ticket with normal priority."""
    tickets = world.state["tickets"]
    ticket_id = f"TCK-{max(int(key[4:]) for key in tickets) + 1}"
    tickets[ticket_id] = {
        "title": args.title,
        "product": args.product,
        "customer": "",
        "status": "open",
        "priority": "normal",
        "owner": "unassigned",
        "labels": {},
        "merged_into": "",
        "notes": {},
    }
    return {"ticket_id": ticket_id}


@registry.tool(mutates=True)
def add_label(world: World, args: LabelChange) -> Any:
    """Add an existing label to a ticket."""
    row = _ticket(world, args.ticket_id)
    if args.label not in world.state["label_names"]:
        raise ToolError("not_found", field="label", labels=world.state["label_names"])
    row["labels"][args.label] = True
    return {"ticket_id": args.ticket_id, "labels": sorted(row["labels"])}


@registry.tool(mutates=True)
def remove_label(world: World, args: LabelChange) -> Any:
    """Remove a label from a ticket."""
    row = _ticket(world, args.ticket_id)
    if args.label not in row["labels"]:
        raise ToolError("precondition_failed", field="label", reason="label_not_on_ticket")
    del row["labels"][args.label]
    return {"ticket_id": args.ticket_id, "labels": sorted(row["labels"])}


@registry.tool(mutates=True)
def assign(world: World, args: Assignment) -> Any:
    """Give a ticket to an available agent."""
    row = _ticket(world, args.ticket_id)
    agent = world.state["agents"].get(args.agent_id)
    if agent is None:
        raise ToolError("not_found", field="agent_id")
    if not agent["available"]:
        raise ToolError(
            "precondition_failed", field="agent_id", reason="agent_away", team=agent["team"]
        )
    row["owner"] = args.agent_id
    return {"ticket_id": args.ticket_id, "owner": args.agent_id}


@registry.tool()
def list_agents(world: World, args: AgentFilter) -> Any:
    """List agents with their team, availability and number of open tickets."""
    teams = sorted({row["team"] for row in world.state["agents"].values()})
    if args.team is not None and args.team not in teams:
        raise ToolError("not_found", field="team", teams=teams)
    return [
        {"agent_id": key, **row}
        for key, row in sorted(world.state["agents"].items())
        if args.team is None or row["team"] == args.team
    ]


@registry.tool(mutates=True)
def merge_duplicates(world: World, args: Merge) -> Any:
    """Close a duplicate ticket into the ticket that stays open."""
    survivor = _ticket(world, args.survivor_id, "survivor_id")
    duplicate = _ticket(world, args.duplicate_id, "duplicate_id")
    if args.survivor_id == args.duplicate_id:
        raise ToolError("precondition_failed", field="duplicate_id", reason="same_ticket")
    if survivor["product"] != duplicate["product"]:
        raise ToolError("precondition_failed", field="duplicate_id", reason="different_products")
    duplicate.update(status="merged", merged_into=args.survivor_id)
    return {"survivor_id": args.survivor_id, "closed": args.duplicate_id}


@registry.tool(mutates=True)
def add_note(world: World, args: Note) -> Any:
    """Add an internal note to a ticket."""
    row = _ticket(world, args.ticket_id)
    key = f"n{len(row['notes']) + 1}"
    row["notes"][key] = args.text
    return {"ticket_id": args.ticket_id, "notes": len(row["notes"])}


@registry.tool(mutates=True)
def set_priority(world: World, args: PriorityChange) -> Any:
    """Set a ticket's priority."""
    _ticket(world, args.ticket_id)["priority"] = args.priority
    return {"ticket_id": args.ticket_id, "priority": args.priority}
