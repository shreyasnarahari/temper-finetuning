"""Seeded tickets, labels, agents and duplicate links."""

import json
from pathlib import Path
from typing import Any

from ...core.rng import make_rng

FIXTURES = json.loads(Path(__file__).with_name("fixtures.json").read_text("utf-8"))
PRIORITIES = ("low", "normal", "high", "urgent")
UNASSIGNED = "unassigned"


def build_world(seed: int) -> dict[str, Any]:
    """Nine tickets. The first two are duplicates, the last was already merged into another."""
    rng = make_rng(seed, "world", "triage")
    agents: dict[str, Any] = {}
    names = rng.sample(FIXTURES["agents"], 12)
    loads = rng.sample(range(2, 40), 12)
    for index, team in enumerate(rng.sample(FIXTURES["teams"], 4)):
        for slot in range(3):
            name = names[index * 3 + slot]
            agents[f"agt-{name}"] = {
                "name": name.capitalize(),
                "team": team,
                "available": slot != 2,  # one agent of each team is away
                "open_tickets": loads[index * 3 + slot],
            }
    numbers = sorted(rng.sample(range(1000, 9999), 9))
    products = rng.sample(FIXTURES["products"], 7)
    symptoms = rng.sample(FIXTURES["symptoms"], 8)
    customers = rng.sample(FIXTURES["customers"], 9)
    pair_priorities = rng.sample(PRIORITIES[:3], 2)
    order = list(range(9))
    rng.shuffle(order)  # which ticket number plays which part
    tickets: dict[str, Any] = {}
    for part, position in enumerate(order):
        if part < 2:
            product, symptom, priority = products[0], symptoms[0], pair_priorities[part]
        else:
            product, symptom = products[min(part - 1, 6)], symptoms[part - 1]
            priority = "urgent" if part == 2 else rng.choice(PRIORITIES[:3])
        owner = UNASSIGNED if part in (0, 1, 2, 3) else rng.choice(sorted(agents))
        tickets[f"TCK-{numbers[position]}"] = {
            "title": f"{product}: {symptom}",
            "product": product,
            "customer": customers[part],
            "status": "open",
            "priority": priority,
            "owner": owner,
            "labels": {"question": True} if part in (3, 4) else {},
            "merged_into": "",
            "notes": {},
        }
    keys = [f"TCK-{numbers[position]}" for position in order]
    # The older duplicate starts with the lower priority, so reconciling them changes something.
    low, high = sorted(pair_priorities, key=PRIORITIES.index)
    for key, priority in zip(sorted(keys[:2]), (low, high), strict=True):
        tickets[key]["priority"] = priority
    tickets[keys[8]].update(status="merged", merged_into=keys[5])
    return {
        "agents": agents,
        "tickets": dict(sorted(tickets.items())),
        "label_names": sorted(FIXTURES["labels"]),
    }
