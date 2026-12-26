from typing import Literal

from pydantic import Field

from ...core.tool import ToolArgs

Priority = Literal["low", "normal", "high", "urgent"]


class TicketRef(ToolArgs):
    ticket_id: str = Field(min_length=1, description="Ticket ID, for example TCK-1042.")


class TicketSearch(ToolArgs):
    query: str = Field(min_length=1, description="Words that must all appear in the ticket.")
    status: Literal["open", "merged"] = "open"


class NewTicket(ToolArgs):
    title: str = Field(min_length=1, max_length=120)
    product: str = Field(min_length=1)


class LabelChange(TicketRef):
    label: str = Field(min_length=1)


class Assignment(TicketRef):
    agent_id: str = Field(min_length=1, description="Agent ID, for example agt-amina.")


class AgentFilter(ToolArgs):
    team: str | None = Field(default=None, min_length=1, description="Only agents of this team.")


class Merge(ToolArgs):
    survivor_id: str = Field(min_length=1, description="Ticket that stays open.")
    duplicate_id: str = Field(min_length=1, description="Ticket that is closed into the survivor.")


class Note(TicketRef):
    text: str = Field(min_length=1, max_length=2000)


class PriorityChange(TicketRef):
    priority: Priority
