"""Seeded services, deploy history, feature flags and metrics."""

import json
from pathlib import Path
from typing import Any

from ...core.rng import make_rng

FIXTURES = json.loads(Path(__file__).with_name("fixtures.json").read_text("utf-8"))


def build_world(seed: int) -> dict[str, Any]:
    """Seven services. Two names run in two regions each, so a name alone is ambiguous."""
    rng = make_rng(seed, "world", "ops")
    pinned = FIXTURES["pinned"].get(str(seed), {})
    reserved = {row["name"] for row in pinned.values()}
    names = rng.sample([n for n in FIXTURES["service_names"] if n not in reserved], 5)
    slots = []
    for name, degraded in ((names[0], (True, False)), (names[1], (False, False))):
        regions = rng.sample(FIXTURES["regions"], 2)
        slots += [(name, region, bad, True) for region, bad in zip(regions, degraded, strict=True)]
    for name, bad in zip(names[2:], (True, False, True), strict=True):
        slots.append((name, rng.choice(FIXTURES["regions"]), bad, False))
    if pinned:
        slots[4] = (pinned["degraded"]["name"], pinned["degraded"]["region"], True, False)
        slots[5] = (pinned["healthy"]["name"], pinned["healthy"]["region"], False, False)

    latencies = rng.sample(range(40, 900), len(slots))
    rates = rng.sample(range(500, 9000), len(slots))
    bad_errors = rng.sample(range(31, 98), len(slots))
    good_errors = rng.sample(range(1, 9), len(slots))
    keys = [f"{v}-{n}" for v in FIXTURES["flag_verbs"] for n in FIXTURES["flag_nouns"]]
    flags = [f"{key}-{rng.randint(10, 99)}" for key in rng.sample(keys, len(slots) + 1)]
    state: dict[str, Any] = {
        "services": {},
        "deploys": {},
        "flags": {},
        "flag_renames": {},
        "metrics": {},
    }
    by_name = {row["name"]: row for row in pinned.values()}
    for index, (name, region, degraded, regional) in enumerate(slots):
        service = f"svc-{name}-{region}" if regional else f"svc-{name}"
        current = rng.randint(12, 240)
        healthy = current - rng.randint(1, 3) if degraded else current
        if name in by_name:
            current = by_name[name]["current_version"]
            healthy = by_name[name]["last_healthy_version"]
        error = (bad_errors if degraded else good_errors)[index] / 10
        state["services"][service] = {
            "name": name,
            "region": region,
            "team": rng.choice(FIXTURES["teams"]),
            "status": "degraded" if degraded else "healthy",
            "current_version": current,
            "last_healthy_version": healthy,
            "error_rate_pct": error,
            "flag": flags[index],
        }
        day = rng.randint(1, 20)
        state["deploys"][service] = {
            f"v{version}": {
                "result": "degraded" if version > healthy else "healthy",
                "deployed_on": f"2025-12-{day + offset:02d}",
            }
            for offset, version in enumerate(range(current - 4, current + 1))
        }
        default = rng.random() < 0.5
        state["flags"][flags[index]] = {
            "service_id": service,
            "default": default,
            # Even slots drifted away from their default.
            "enabled": not default if index % 2 == 0 else default,
        }

        def series(latest: float, spread: float, digits: int) -> list[float]:
            past = [round(latest * (1 + spread * rng.uniform(-1, 1)), digits) for _ in range(5)]
            return [*past, latest]

        state["metrics"][service] = {
            "latency_ms": [int(v) for v in series(latencies[index], 0.3, 0)],
            "error_rate_pct": series(error, 0.3, 1),
            "requests_per_s": [int(v) for v in series(rates[index], 0.2, 0)],
        }
    state["flag_renames"][flags[-1]] = flags[rng.randrange(len(slots))]
    return state
