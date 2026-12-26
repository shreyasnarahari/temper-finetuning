"""Seeded alerts, traces, logs, runbooks and an on-call rota."""

import json
from pathlib import Path
from typing import Any

from ...core.rng import make_rng

FIXTURES = json.loads(Path(__file__).with_name("fixtures.json").read_text("utf-8"))


def _clock(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def build_world(seed: int) -> dict[str, Any]:
    """Seven alerts. One is critical, two are low, and two share a trace."""
    rng = make_rng(seed, "world", "incident")
    components = sorted(FIXTURES["components"])
    services = rng.sample(FIXTURES["services"], 6)
    people = rng.sample(FIXTURES["people"], 8)
    alert_ids = rng.sample(range(1000, 9999), 7)
    trace_ids = rng.sample(range(10_000, 99_999), 7)
    book_ids = rng.sample(range(100, 999), 5)
    teams = {
        team: {"primary": people[2 * i], "secondary": people[2 * i + 1]}
        for i, team in enumerate(rng.sample(FIXTURES["teams"], 4))
    }
    severities = ["critical", "low", "low", "high", "high", "high", "high"]
    alerts, traces, logs = {}, {}, {}
    owner = {service: rng.choice(sorted(teams)) for service in services}
    causes = {service: rng.choice(components) for service in services}
    codes = dict(zip(services, rng.sample(range(100, 999), len(services)), strict=True))
    for index in range(7):
        service = services[index % 6]
        shared = index == 6  # the seventh alert repeats the first high alert's trace
        if shared:
            service = services[3]
        trace = trace_ids[3] if shared else trace_ids[index]
        started = rng.randint(60, 1200)
        alerts[f"ALR-{alert_ids[index]}"] = {
            "service": service,
            "team": owner[service],
            "severity": severities[index],
            "status": "open",
            "opened_at": _clock(started),
            "trace_id": f"TRC-{trace}",
            "summary": f"{service} is slower than its target",
            "runbook": "",
        }
        if not shared:
            spans = dict(zip(components, rng.sample(range(5, 90), len(components)), strict=True))
            spans[causes[service]] = rng.randint(400, 2500)
            traces[f"TRC-{trace}"] = {"service": service, "spans_ms": spans}
    for service in services:
        cause = causes[service]
        symptom = FIXTURES["components"][cause]["symptom"]
        early = sorted(rng.sample(range(60, 700), rng.randint(1, 3)))
        late = sorted(rng.sample(range(740, 1380), rng.randint(4, 6)))
        lines = [
            (minute, f"ERROR {cause}: {symptom} (code E{codes[service]})")
            for minute in (*early, *late)
        ]
        lines += [(m, "INFO request served") for m in rng.sample(range(60, 1380), 4)]
        logs[service] = [f"{_clock(minute)} {text}" for minute, text in sorted(lines)]
    runbooks = {
        f"RB-{book_ids[i]}": {
            "component": component,
            "action": FIXTURES["components"][component]["action"],
        }
        for i, component in enumerate(components)
    }
    return {
        "alerts": dict(sorted(alerts.items())),
        "traces": dict(sorted(traces.items())),
        "rotated_traces": {f"TRC-{trace_ids[6]}": f"TRC-{trace_ids[rng.randrange(6)]}"},
        "logs": dict(sorted(logs.items())),
        "runbooks": dict(sorted(runbooks.items())),
        "retired_runbooks": {f"RB-{book_ids[4]}": rng.choice(sorted(runbooks))},
        "rota": teams,
        "pages": {},
        "timeline": {},
    }
