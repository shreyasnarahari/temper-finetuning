"""An immutable corpus with writable notes and citations."""

import json
from pathlib import Path
from typing import Any

from ...core.rng import make_rng

FIXTURES = json.loads(Path(__file__).with_name("fixtures.json").read_text("utf-8"))


def build_world(seed: int) -> dict[str, Any]:
    """Four subjects, each surveyed in two different years with different figures."""
    rng = make_rng(seed, "world", "research")
    subjects = rng.sample(FIXTURES["subjects"], 4)
    numbers = rng.sample(range(1000, 9999), 11)
    docs: dict[str, Any] = {}
    # Every figure in a world is distinct, so a value identifies its source.
    values = {
        name: rng.sample(range(spec["low"], spec["high"]), 8)
        for name, spec in FIXTURES["sections"].items()
    }
    for index, subject in enumerate(subjects):
        first = rng.randint(2004, 2014)
        for edition, year in enumerate((first, first + rng.randint(3, 9))):
            slot = index * 2 + edition
            readings = rng.sample(range(20, 400), len(FIXTURES["months"]))
            docs[f"DOC-{numbers[slot]}"] = {
                "title": f"{subject} survey {year}",
                "subject": subject,
                "year": year,
                "publisher": rng.choice(FIXTURES["publishers"]),
                "sections": {
                    name: {
                        "value": values[name][slot],
                        "text": spec["text"].format(subject=subject, value=values[name][slot]),
                    }
                    for name, spec in FIXTURES["sections"].items()
                },
                "table": dict(zip(FIXTURES["months"], readings, strict=True)),
            }
    keys = list(docs)
    noted = rng.choice(keys)
    topic = rng.choice(sorted(FIXTURES["sections"]))
    row = docs[noted]
    figure = row["sections"][topic]["value"]
    return {
        "docs": dict(sorted(docs.items())),
        "withdrawn": {f"DOC-{numbers[8]}": rng.choice(keys)},
        "notes": {
            f"NOTE-{numbers[9]}": {
                "title": f"{row['subject']} {topic}",
                "body": f"{row['subject']}, {row['year']}: {topic} is {figure}.",
            }
        },
        "citations": {
            f"CIT-{numbers[10]}": {
                "doc_id": keys[0],
                "section": "storage",
                "claim": docs[keys[0]]["sections"]["storage"]["text"],
            }
        },
    }
