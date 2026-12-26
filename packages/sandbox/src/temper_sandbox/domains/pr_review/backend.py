"""Seeded pull requests with numbered hunks, CI results and review state."""

import json
from pathlib import Path
from typing import Any

from ...core.rng import make_rng

FIXTURES = json.loads(Path(__file__).with_name("fixtures.json").read_text("utf-8"))
ROLES = ("broken_ci", "clean", "defect", "untested", "answered")


def build_world(seed: int) -> dict[str, Any]:
    """Five pull requests, each with one property that decides its review."""
    rng = make_rng(seed, "world", "pr_review")
    numbers = rng.sample(range(1000, 9999), 5)
    areas = rng.sample(FIXTURES["areas"], 12)
    prs: dict[str, Any] = {}
    renames, shifts = {}, {}
    for index, role in enumerate(ROLES):
        pr_id = f"PR-{numbers[index]}"
        paths = [f"app/{areas[index * 2]}.py", f"app/{areas[index * 2 + 1]}.py"]
        files = {}
        sizes = rng.sample(range(2, 7), 2)
        for path, size in zip(paths, sizes, strict=True):
            start = rng.randint(10, 300)
            texts = rng.sample(FIXTURES["harmless"], size)
            files[path] = {str(start + i): text for i, text in enumerate(texts)}
        if role != "untested":
            start = rng.randint(5, 60)
            name = f"tests/test_{areas[index * 2]}.py"
            files[name] = {str(start): "    assert run() == expected"}
        for extra in rng.sample(areas, rng.randint(0, 2)):
            files[f"docs/{extra}.md"] = {str(rng.randint(3, 90)): "See the changelog."}
        names = rng.sample(FIXTURES["checks"], 5)
        required, optional = names[:3], names[3:]
        checks = {name: {"status": "passed", "required": name in required} for name in names}
        # A failing optional check is noise that must not block a merge.
        checks[rng.choice(optional)]["status"] = "failed"
        if role == "broken_ci":
            checks[rng.choice(required)]["status"] = "failed"
        comments = {}
        if role == "defect":
            kind = rng.choice(sorted(FIXTURES["defects"]))
            line = rng.choice(sorted(files[paths[0]]))
            text = FIXTURES["defects"][kind]["line"].format(n=rng.randint(100, 999))
            files[paths[0]][line] = text
        if role == "answered":
            line = rng.choice(sorted(files[paths[0]]))
            wanted = rng.randint(20, 90)
            fixed = rng.random() < 0.5
            files[paths[0]][line] = f"    timeout = {wanted if fixed else wanted + 7}"
            comments["CMT-0"] = {
                "path": paths[0],
                "line": int(line),
                "body": f"Please set the timeout to {wanted} here.",
            }
        prs[pr_id] = {
            "title": f"{rng.choice(FIXTURES['verbs'])} {areas[index * 2]}",
            "author": rng.choice(FIXTURES["authors"]),
            "files": files,
            "checks": checks,
            "comments": comments,
            "review": {"verdict": "", "reason": ""},
        }
        renames[pr_id] = {f"app/legacy_{areas[index * 2]}.py": paths[0]}
        moved = rng.choice(sorted(files[paths[0]]))
        shifts[pr_id] = {"path": paths[0], "from": int(moved) + 400, "to": int(moved)}
    return {"prs": dict(sorted(prs.items())), "renames": renames, "shifts": shifts}
