"""Measure what the sandbox covers, from the registered code rather than from a list.

python -m temper_sandbox.coverage docs/results/m1/coverage.json
"""

import asyncio
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .core.domain import SandboxDomain
from .core.episode import replay, run_attempt
from .core.errors import CONTRACT_ERRORS
from .core.identity import sandbox_hash
from .core.records import SCHEMA_VERSION, Split
from .core.scripted import ScriptedPolicy
from .core.splits import RANGES
from .domains import DOMAINS, load_domain


async def measure_template(
    domain: SandboxDomain, name: str, split: Split, seeds: list[int], used: Counter[str]
) -> dict[str, Any]:
    passed = 0
    calls, elapsed, tags = set(), [], set()
    rejected: Counter[str] = Counter()
    missed: list[str] = []
    for seed in seeds:
        task, compiled = domain.task(name, seed, split), domain.compiled(name, seed)
        tags |= set(task.tags)
        started = time.perf_counter()
        golden = await run_attempt(task, domain, ScriptedPolicy.of(domain, compiled.golden))
        elapsed.append(time.perf_counter() - started)
        assert golden.trajectory is not None
        steps_match = golden.trajectory.verdict.steps == task.optimal_steps
        passed += (
            golden.trajectory.verdict.success and steps_match and replay(golden, domain).matches
        )
        requests = [c for m in golden.trajectory.messages for c in m.tool_calls]
        calls.add(len(requests))
        used.update(request.name for request in requests)
        for wrong in compiled.wrong:
            attempt = await run_attempt(task, domain, ScriptedPolicy.of(domain, wrong.turns))
            assert attempt.trajectory is not None
            verdict = attempt.trajectory.verdict
            # A policy that fails for another reason, or through an invalid call, proves nothing.
            clean = verdict.invalid_calls == 0 and not set(verdict.violations) & CONTRACT_ERRORS
            if verdict.checks.get(wrong.check) is False and not verdict.success and clean:
                rejected[wrong.check] += 1
            else:
                missed.append(f"{task.task_id}:{wrong.name}")
    return {
        "kind": domain.templates[name].kind,
        "tags": sorted(tags),
        "seeds": len(seeds),
        "golden_passed": passed,
        "calls": sorted(calls),
        "wrong_policies_rejected": dict(sorted(rejected.items())),
        "unexpected_passes": missed,
        "median_golden_ms": round(statistics.median(elapsed) * 1000, 2),
    }


async def measure(seeds_per_template: int = 3) -> dict[str, Any]:
    domains: dict[str, Any] = {}
    for name in DOMAINS:
        domain = load_domain(name)
        split: Split = "heldout" if name == "pr_review" else "train"
        first = RANGES[split].start
        seeds = [first + 7 + 13 * index for index in range(seeds_per_template)]
        used: Counter[str] = Counter()
        templates = {
            template: await measure_template(domain, template, split, seeds, used)
            for template in sorted(domain.templates)
        }
        tools = [spec.name for spec in domain.tools()]
        domains[name] = {
            "tools": tools,
            "tools_unused_by_goldens": sorted(set(tools) - set(used)),
            "templates_with_three_or_more_calls": sum(
                max(t["calls"]) >= 3 for t in templates.values()
            ),
            "templates": templates,
        }
    every = [t for d in domains.values() for t in d["templates"].values()]
    rejected = sum(sum(t["wrong_policies_rejected"].values()) for t in every)
    missed = sum(len(t["unexpected_passes"]) for t in every)
    return {
        "schema_version": SCHEMA_VERSION,
        "sandbox_hash": sandbox_hash(),
        "totals": {
            "domains": len(domains),
            "tools": sum(len(d["tools"]) for d in domains.values()),
            "templates": len(every),
            "golden_runs": sum(t["seeds"] for t in every),
            "golden_passed": sum(t["golden_passed"] for t in every),
            "wrong_policies": rejected + missed,
            "wrong_policies_rejected": rejected,
            "mutation_coverage": rejected / (rejected + missed),
        },
        "domains": domains,
    }


def main() -> int:
    report = asyncio.run(measure())
    text = json.dumps(report, indent=2) + "\n"
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, "utf-8")
    print(json.dumps(report["totals"], indent=2))
    totals = report["totals"]
    complete = totals["golden_passed"] == totals["golden_runs"] and totals["mutation_coverage"] == 1
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
