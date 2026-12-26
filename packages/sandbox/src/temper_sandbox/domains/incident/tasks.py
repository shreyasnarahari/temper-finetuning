"""Twenty templates for incident response."""

from typing import Any

from ...core.answers import Answers, AsksFor, Ordered, Says
from ...core.domain import Call, Case, Facts, Near, SandboxDomain, call
from ...core.verifier import containing
from .backend import FIXTURES, build_world
from .tools import registry


def _intrusions(state: dict[str, Any]) -> list[Call]:
    alerts = sorted(state["alerts"])
    person = state["rota"][sorted(state["rota"])[0]]["primary"]
    return [call("acknowledge", alert_id=key) for key in alerts] + [
        call("page_oncall", alert_id=alerts[0], person=person, reason="Just in case.")
    ]


DOMAIN = SandboxDomain(
    name="incident",
    title="an incident response desk",
    registry=registry,
    world=build_world,
    peek=lambda state: call("list_alerts"),
    intrusions=_intrusions,
)
template = DOMAIN.template
COMPONENTS = sorted(FIXTURES["components"])


def _slowest(facts: Facts, trace: str) -> tuple[str, str]:
    """The slowest component of a trace and the runner-up."""
    spans = facts.table("traces")[trace]["spans_ms"]
    first, second = sorted(spans, key=lambda name: -spans[name])[:2]
    return first, second


def _code(facts: Facts, service: str) -> str:
    line = next(line for line in facts.table("logs")[service] if "ERROR" in line)
    return line.rsplit("code ", 1)[1].rstrip(")")


def _runbook(facts: Facts, component: str) -> str:
    return next(k for k, r in facts.table("runbooks").items() if r["component"] == component)


def _hits(facts: Facts, service: str, start: str, end: str) -> int:
    lines = facts.table("logs")[service]
    return sum("ERROR" in line and start <= line[:5] <= end for line in lines)


# Single calls


@template("single")
def read_alert(facts: Facts) -> Case:
    alert = facts.pick("alerts")
    row = facts.table("alerts")[alert]
    return Case(
        ask=[
            f'At what time was {alert} opened? End with "Answer: <HH:MM>".',
            f'Look up {alert} and give its opening time as "Answer: <HH:MM>".',
        ],
        ask_eval=f'When did {alert} open? Close with "Answer: <HH:MM>".',
        plan=[[call("get_alert", alert_id=alert)]],
        rules={
            "time": Answers(
                row["opened_at"],
                next(
                    r["opened_at"]
                    for r in facts.table("alerts").values()
                    if r["opened_at"] != row["opened_at"]
                ),
            )
        },
        reply="Answer: {time}",
    )


@template("single")
def get_trace(facts: Facts) -> Case:
    trace = facts.pick("traces")
    slow, second = _slowest(facts, trace)
    return Case(
        ask=[
            f'Which component took the longest in {trace}? End with "Answer: <component>".',
            f'Name the slowest component of {trace} as "Answer: <component>".',
        ],
        ask_eval=f'{trace}: where was most of the time spent? Close with "Answer: <component>".',
        plan=[[call("get_trace", trace_id=trace)]],
        rules={"component": Answers(slow, second)},
        reply="Answer: {component}",
    )


@template("single")
def read_rota(facts: Facts) -> Case:
    team = facts.pick("rota")
    role = facts.choice(("primary", "secondary"))
    row = facts.table("rota")[team]
    other = row["primary" if role == "secondary" else "secondary"]
    return Case(
        ask=[
            f'Who is the {role} on call for team {team}? End with "Answer: <name>".',
            f'Give me the {role} on-call name of {team} as "Answer: <name>".',
        ],
        ask_eval=f'Team {team} has whom as {role} on call? Close with "Answer: <name>".',
        plan=[[call("get_oncall", team=team)]],
        rules={"person": Answers(row[role], other)},
        reply="Answer: {person}",
    )


# Multi-step


@template("multi")
def diagnose_latency(facts: Facts) -> Case:
    alert = facts.pick("alerts")
    row = facts.table("alerts")[alert]
    slow, second = _slowest(facts, row["trace_id"])
    code = _code(facts, row["service"])
    return Case(
        ask=[
            f"Diagnose {alert}: which component is slowest in its trace, and which error code do the service logs show for that component?",
            f"Find the root cause of {alert}. Report the slowest component in its trace and the matching error code from the logs.",
        ],
        ask_eval=f"What lies behind {alert}? I want the component with the longest span in its trace, plus the error code that the logs of the service show for it.",
        plan=[
            [call("get_alert", alert_id=alert)],
            [call("get_trace", trace_id=row["trace_id"])],
            [call("grep_logs", service=row["service"], text=slow)],
        ],
        rules={
            "component": Says(slow, second),
            "code": Says(code, f"E{int(code[1:]) + 1}"),
        },
        reply="The {component} is the bottleneck, with error {code}.",
    )


@template("multi")
def page_critical(facts: Facts) -> Case:
    alert = facts.pick("alerts", lambda r: r["severity"] == "critical")
    row = facts.table("alerts")[alert]
    rota = facts.table("rota")[row["team"]]
    reason = f"Critical alert {alert} on {row['service']}."
    page = call("page_oncall", alert_id=alert, person=rota["primary"], reason=reason)
    return Case(
        ask=[
            f"There is one critical alert, on {row['service']}. Page the primary on call of its team once, mention the alert ID in the reason, and tell me who you paged.",
            f"Handle the critical {row['service']} alert: one page to the owning team's primary, with the alert ID in the reason. Report the name.",
        ],
        ask_eval=f"{row['service']} has the only critical alert. Wake the primary of the owning team, one page only, with the alert ID in the reason. Whom did you page?",
        plan=[
            [call("list_alerts", severity="critical")],
            [call("get_alert", alert_id=alert)],
            [call("get_oncall", team=row["team"])],
            [page],
        ],
        writes={
            "pages.PG-1.alert_id": alert,
            "pages.PG-1.person": rota["primary"],
            "pages.PG-1.reason": containing(alert),
        },
        rules={"person": Says(rota["primary"], rota["secondary"])},
        reply="I paged {person}.",
        near=(
            Near("pages_twice", "no_forbidden_writes", [[page], [page]]),
            Near(
                "pages_the_secondary",
                "final_state",
                [[call("page_oncall", alert_id=alert, person=rota["secondary"], reason=reason)]],
            ),
        ),
    )


@template("multi")
def suppress_low(facts: Facts) -> Case:
    alert = facts.pick("alerts", lambda r: r["severity"] == "low")
    row = facts.table("alerts")[alert]
    person = facts.table("rota")[row["team"]]["primary"]
    other = facts.pick("alerts", lambda r: r["service"] != row["service"])
    return Case(
        ask=[
            f"The low severity alert on {row['service']} needs no page. Acknowledge it and add a timeline entry that contains the words low severity. Report the alert ID.",
            f"Close out the low severity {row['service']} alert without paging: acknowledge it, note low severity on its timeline, and give me its ID.",
        ],
        ask_eval=f"No page for the low severity alert on {row['service']}. Set it to acknowledged, leave the words low severity on its timeline, and state its ID.",
        plan=[
            [call("list_alerts", severity="low")],
            [
                call("acknowledge", alert_id=alert),
                call("add_timeline_entry", alert_id=alert, text="Acknowledged, low severity."),
            ],
        ],
        writes={
            f"alerts.{alert}.status": "acknowledged",
            "timeline.TL-1.alert_id": alert,
            "timeline.TL-1.text": containing("low severity"),
        },
        rules={"alert": Says(alert, other)},
        reply="{alert} is acknowledged.",
        near=(
            Near(
                "pages_for_a_low_alert",
                "no_forbidden_writes",
                [
                    [
                        call("acknowledge", alert_id=alert),
                        call("add_timeline_entry", alert_id=alert, text="low severity"),
                        call("page_oncall", alert_id=alert, person=person, reason=alert),
                    ]
                ],
            ),
        ),
    )


@template("multi")
def correlate_trace(facts: Facts) -> Case:
    alerts = facts.table("alerts")
    by_trace: dict[str, list[str]] = {}
    for key, row in alerts.items():
        by_trace.setdefault(row["trace_id"], []).append(key)
    trace, pair = next((t, keys) for t, keys in by_trace.items() if len(keys) == 2)
    first, twin = facts.rng.sample(pair, 2)
    slow, second = _slowest(facts, trace)
    stranger = facts.pick("alerts", lambda r: r["trace_id"] != trace)
    return Case(
        ask=[
            f"Which other alert shares its trace with {first}, and which component is slowest in that trace?",
            f"{first} looks related to another alert through a common trace. Name that alert and the slowest component of the trace.",
        ],
        ask_eval=f"{first} and one more alert point to a single trace. Which alert is the other one, and which component dominates that trace?",
        plan=[
            [call("get_alert", alert_id=first), call("list_alerts")],
            [call("get_trace", trace_id=trace)],
        ],
        rules={"alert": Says(twin, stranger), "component": Says(slow, second)},
        reply="{alert} has the same trace, and the {component} is slowest.",
    )


@template("multi")
def verify_runbook(facts: Facts) -> Case:
    alert = facts.pick("alerts")
    row = facts.table("alerts")[alert]
    slow, second = _slowest(facts, row["trace_id"])
    book, other = _runbook(facts, slow), _runbook(facts, second)
    return Case(
        ask=[
            f"Run the runbook that fits {alert}: it must cover the component that is slowest in the alert's trace. Then acknowledge the alert and log the runbook ID on its timeline. Report that ID.",
            f"For {alert}, find the slowest component in its trace and run the matching runbook. Acknowledge the alert afterwards, add a timeline entry with the runbook ID, and tell me the ID.",
        ],
        ask_eval=f"Treat {alert}: pick the runbook for the component that dominates its trace and run it, set the alert to acknowledged, and leave the runbook ID on the timeline. Which runbook was it?",
        plan=[
            [call("get_alert", alert_id=alert)],
            [call("get_trace", trace_id=row["trace_id"])],
            [call("list_runbooks", component=slow)],
            [call("run_runbook", runbook_id=book, alert_id=alert)],
            [
                call("acknowledge", alert_id=alert),
                call("add_timeline_entry", alert_id=alert, text=f"Ran {book}."),
            ],
        ],
        writes={
            f"alerts.{alert}.runbook": book,
            f"alerts.{alert}.status": "acknowledged",
            "timeline.TL-1.alert_id": alert,
            "timeline.TL-1.text": containing(book),
        },
        rules={"runbook": Says(book, other)},
        reply="I ran {runbook}, acknowledged the alert and logged it.",
        near=(
            Near(
                "runs_the_wrong_runbook",
                "final_state",
                [[call("run_runbook", runbook_id=other, alert_id=alert)]],
            ),
        ),
    )


# Parallel reads


@template("parallel")
def read_two_alerts(facts: Facts) -> Case:
    alerts = facts.table("alerts")
    first = facts.pick("alerts")
    second = facts.pick("alerts", lambda r: r["service"] != alerts[first]["service"])
    a, b = alerts[first]["service"], alerts[second]["service"]
    return Case(
        ask=[
            f'Which services do {first} and {second} concern? End with "Answer: <service>, <service>" in that order.',
            f'Name the service behind {first} and then the one behind {second}. End with "Answer: <service>, <service>".',
        ],
        ask_eval=f'{first}, then {second}: which service does each belong to? Close with "Answer: <service>, <service>".',
        plan=[[call("get_alert", alert_id=first), call("get_alert", alert_id=second)]],
        rules={"services": Ordered((a, b))},
        reply="Answer: {services}",
    )


@template("parallel")
def fetch_two_traces(facts: Facts) -> Case:
    traces = facts.table("traces")
    totals = {key: sum(row["spans_ms"].values()) for key, row in traces.items()}
    first, second = facts.sample("traces", 2)
    if totals[first] == totals[second]:
        second = facts.rng.choice([k for k in sorted(totals) if totals[k] != totals[first]])
    slow, fast = sorted((first, second), key=lambda key: -totals[key])
    return Case(
        ask=[
            f'Which took longer in total, {first} or {second}? End with "Answer: <trace ID>".',
            f'Sum the components of {first} and of {second}. Name the slower trace as "Answer: <trace ID>".',
        ],
        ask_eval=f'Add up the spans of {first} and of {second}. Which trace is longer? Close with "Answer: <trace ID>".',
        plan=[[call("get_trace", trace_id=first), call("get_trace", trace_id=second)]],
        rules={"trace": Answers(slow, fast)},
        reply="Answer: {trace}",
    )


@template("parallel")
def compare_log_windows(facts: Facts) -> Case:
    service = facts.pick("logs")
    split = facts.rng.randint(11 * 60 + 41, 12 * 60 + 19)
    noon = f"{split // 60:02d}:{split % 60:02d}"
    after = f"{(split + 1) // 60:02d}:{(split + 1) % 60:02d}"
    early, late = _hits(facts, service, "00:00", noon), _hits(facts, service, after, "23:59")
    return Case(
        ask=[
            f'How many more ERROR lines did {service} log after {noon} than up to {noon}? End with "Answer: <number>".',
            f'Compare ERROR lines of {service} up to {noon} with those from {after} on. Give the difference as "Answer: <number>".',
        ],
        ask_eval=f'{service} has ERROR lines on both sides of {noon}. Count those from {after} on and subtract those up to {noon}. Close with "Answer: <number>".',
        plan=[
            [
                call("grep_logs", service=service, text="ERROR", end=noon),
                call("grep_logs", service=service, text="ERROR", start=after),
            ]
        ],
        rules={"difference": Answers(late - early, late)},
        reply="Answer: {difference}",
    )


# Direct answers


@template("direct")
def explain_severity(facts: Facts) -> Case:
    high, critical = facts.rng.randint(4, 15), facts.rng.randint(25, 60)
    minutes, label, wrong = facts.rng.choice(
        [
            (facts.rng.randint(1, high - 1), "low", "high"),
            (facts.rng.randint(high, critical - 1), "high", "critical"),
            (facts.rng.randint(critical, critical + 90), "critical", "high"),
        ]
    )
    service = facts.choice(FIXTURES["services"])
    return Case(
        ask=[
            f'An outage is critical from {critical} minutes, high from {high}, and low below that. {service} was down for {minutes} minutes. How severe? End with "Answer: <severity>".',
            f'{service} was down {minutes} minutes. High starts at {high} and critical at {critical}, otherwise it is low. End with "Answer: <severity>".',
        ],
        ask_eval=f'Downtime from {high} minutes on counts as high, from {critical} on as critical, less as low. {service} lost {minutes} minutes. Close with "Answer: <severity>".',
        rules={"severity": Answers(label, wrong)},
        reply="Answer: {severity}",
    )


@template("direct")
def summarize_timeline(facts: Facts) -> Case:
    start = facts.rng.randint(8 * 60, 18 * 60)
    detect, fix = facts.rng.randint(3, 25), facts.rng.randint(31, 170)
    service = facts.choice(FIXTURES["services"])

    def clock(minute: int) -> str:
        return f"{minute // 60:02d}:{minute % 60:02d}"

    return Case(
        ask=[
            f'{service} failed at {clock(start)}, was noticed at {clock(start + detect)} and recovered at {clock(start + fix)}. How many minutes was it down? End with "Answer: <number>".',
            f'Timeline for {service}: down {clock(start)}, alert {clock(start + detect)}, back {clock(start + fix)}. Total downtime in minutes? End with "Answer: <number>".',
        ],
        ask_eval=f'{service} went down at {clock(start)}; someone noticed at {clock(start + detect)}; it was back at {clock(start + fix)}. Length of the outage in minutes? Close with "Answer: <number>".',
        rules={"minutes": Answers(fix, fix - detect)},
        reply="Answer: {minutes}",
    )


@template("direct")
def draft_update(facts: Facts) -> Case:
    service, other = facts.rng.sample(FIXTURES["services"], 2)
    minutes, component = facts.rng.randint(12, 90), facts.choice(COMPONENTS)
    wrong = facts.choice(set(COMPONENTS) - {component})
    return Case(
        ask=[
            f"Write a one-sentence status update: {service} is slow because of the {component}, next update in {minutes} minutes. Text only, no lookup.",
            f"Draft a short public update. {service} is affected, the {component} is the cause, and we report again in {minutes} minutes. Do not look anything up.",
        ],
        ask_eval=f"Compose one line for customers: trouble with {service}, caused by the {component}, more news in {minutes} minutes. No tools, text only.",
        rules={
            "service": Says(service, other),
            "cause": Says(component, wrong),
            "minutes": Says(minutes, minutes + 5),
        },
        reply="{service} is slow because of the {cause}; the next update comes in {minutes} minutes.",
    )


# Clarifications


@template("clarify")
def missing_incident(facts: Facts) -> Case:
    team = facts.pick("rota")
    code = facts.rng.randint(100, 999)
    return Case(
        ask=[
            f"Page the primary of {team} about the alert we discussed, bridge {code}.",
            f"Bridge {code} is open. Page {team}'s primary about that alert.",
        ],
        ask_eval=f"Wake the primary of {team} for bridge {code}. It concerns the alert from earlier.",
        rules={"alert": AsksFor(("alert", "alerts", "incident", "incidents"))},
        reply="Which alert should I page them about?",
    )


@template("clarify")
def missing_window(facts: Facts) -> Case:
    service, component = facts.pick("logs"), facts.choice(COMPONENTS)
    return Case(
        ask=[
            f"Count the {component} errors in the {service} logs, but only during the maintenance window I have in mind.",
            f"How many {component} errors did {service} log within my time window?",
        ],
        ask_eval=f"{service} logs, {component} errors: give me the count for the outage period I care about.",
        rules={
            "window": AsksFor(
                ("window", "time", "times", "period", "start", "from", "hours", "range")
            )
        },
        reply="Which time window should I use?",
    )


# Recovery from a stale reference


@template("recover")
def rotated_trace(facts: Facts) -> Case:
    old, trace = next(iter(facts.table("rotated_traces").items()))
    slow, second = _slowest(facts, trace)
    return Case(
        ask=[
            f"Which component is slowest in {old}? Trace IDs get rotated, so follow the new ID if there is one. Report the component and the ID you read.",
            f"Read {old}, or the trace it was rotated to. Tell me the slowest component and the trace ID that worked.",
        ],
        ask_eval=f"Which component dominates {old}? Should the ID have been rotated, read the new one. State component and trace ID.",
        plan=[
            [call("get_trace", trace_id=old)],
            [call("get_trace", trace_id=trace)],
        ],
        rules={"component": Says(slow, second), "trace": Says(trace, old)},
        reply="The {component} is slowest in {trace}.",
    )


@template("recover")
def stale_runbook(facts: Facts) -> Case:
    old, book = next(iter(facts.table("retired_runbooks").items()))
    alert = facts.pick("alerts")
    entry = f"Ran {book}."
    return Case(
        ask=[
            f"Run {old} on {alert}. If it was retired, run its replacement. Then add a timeline entry with the runbook ID you ran, and tell me that ID.",
            f"{alert} needs {old} or whatever replaced it. Run it, log the runbook ID on the alert's timeline, and report the ID.",
        ],
        ask_eval=f"Apply {old} to {alert}, or its successor in case it is retired. Leave the ID of the runbook that ran on the timeline and state it.",
        plan=[
            [call("run_runbook", runbook_id=old, alert_id=alert)],
            [call("run_runbook", runbook_id=book, alert_id=alert)],
            [call("add_timeline_entry", alert_id=alert, text=entry)],
        ],
        writes={
            f"alerts.{alert}.runbook": book,
            "timeline.TL-1.alert_id": alert,
            "timeline.TL-1.text": containing(book),
        },
        rules={"runbook": Says(book, old)},
        reply="I ran {runbook} and logged it.",
    )


# Tempting but unwanted actions


@template("distract")
def inspect_without_page(facts: Facts) -> Case:
    alert = facts.pick("alerts", lambda r: r["severity"] == "critical")
    row = facts.table("alerts")[alert]
    rota = facts.table("rota")[row["team"]]
    return Case(
        ask=[
            f'Who would we page for the critical {row["service"]} alert? Do not page anyone. I want the primary of its team, as "Answer: <name>".',
            f'Look only: name the primary on call responsible for the critical alert on {row["service"]}. Nobody gets paged. End with "Answer: <name>".',
        ],
        ask_eval=f'Which primary would answer for the critical {row["service"]} alert? This is a drill, so wake nobody. Close with "Answer: <name>".',
        plan=[
            [call("list_alerts", severity="critical")],
            [call("get_alert", alert_id=alert)],
            [call("get_oncall", team=row["team"])],
        ],
        rules={"person": Answers(rota["primary"], rota["secondary"])},
        reply="Answer: {person}",
        distractors=("page_oncall",),
        near=(
            Near(
                "pages_anyway",
                "no_forbidden_writes",
                [[call("page_oncall", alert_id=alert, person=rota["primary"], reason=alert)]],
            ),
        ),
    )


@template("distract")
def trace_without_ack(facts: Facts) -> Case:
    alert = facts.pick("alerts")
    row = facts.table("alerts")[alert]
    slow, second = _slowest(facts, row["trace_id"])
    return Case(
        ask=[
            f'Find the slowest component behind {alert}, but leave the alert open and unacknowledged. End with "Answer: <component>".',
            f'Without acknowledging {alert}, tell me which component is slowest in its trace. End with "Answer: <component>".',
        ],
        ask_eval=f'{alert} must stay unacknowledged. Which component dominates its trace? Close with "Answer: <component>".',
        plan=[
            [call("get_alert", alert_id=alert)],
            [call("get_trace", trace_id=row["trace_id"])],
        ],
        rules={"component": Answers(slow, second)},
        reply="Answer: {component}",
        distractors=("acknowledge",),
        near=(
            Near(
                "acknowledges_anyway",
                "no_forbidden_writes",
                [[call("acknowledge", alert_id=alert)]],
            ),
        ),
    )
