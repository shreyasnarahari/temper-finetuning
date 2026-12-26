from typing import Literal

from pydantic import Field

from ...core.tool import ToolArgs

Severity = Literal["low", "high", "critical"]
Component = Literal["cache", "database", "network", "queue"]
CLOCK_TIME = r"^([01]\d|2[0-3]):[0-5]\d$"


class AlertFilter(ToolArgs):
    severity: Severity | None = None


class AlertRef(ToolArgs):
    alert_id: str = Field(min_length=1, description="Alert ID, for example ALR-3021.")


class LogQuery(ToolArgs):
    service: str = Field(min_length=1)
    text: str = Field(min_length=1, description="Text that the line must contain.")
    start: str = Field(default="00:00", pattern=CLOCK_TIME, description="First minute, HH:MM.")
    end: str = Field(default="23:59", pattern=CLOCK_TIME, description="Last minute, HH:MM.")


class TraceRef(ToolArgs):
    trace_id: str = Field(min_length=1)


class RunbookFilter(ToolArgs):
    component: Component | None = None


class RunbookRun(AlertRef):
    runbook_id: str = Field(min_length=1)


class TeamRef(ToolArgs):
    team: str = Field(min_length=1)


class Page(AlertRef):
    person: str = Field(min_length=1, description="Name of the person to page.")
    reason: str = Field(min_length=1, max_length=500)


class TimelineEntry(AlertRef):
    text: str = Field(min_length=1, max_length=1000)
