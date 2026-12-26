"""Builders shared by the engine tests."""

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from temper_engine.campaign import CampaignRun, Outcome, open_campaign
from temper_engine.config import Campaign
from temper_engine.overlap import EvaluationIndex
from temper_engine.scripted import ScriptedSampler
from temper_sandbox.core.domain import Turn
from temper_sandbox.domains import load_domain

ROOT = Path(__file__).resolve().parents[1]
QUOTAS = {
    "minimum": {
        "no_call": 0.15,
        "clarify": 0.10,
        "parallel": 0.15,
        "three_calls": 0.30,
        "error_recovery": 0.10,
    },
    "template_share": 0.1,
}


def campaign(**changes: Any) -> Campaign:
    values = {
        "campaign": "test",
        "version": "test",
        "namespace": "test",
        "license": "unlicensed-internal",
        "seed": 3407,
        "proposal_batch_size": 8,
        "sample_temperatures": [0.3, 0.7, 1.0],
        "top_p": 0.95,
        "top_k": 64,
        "target_verified": 20,
        "quotas": QUOTAS,
        "audit_every": 10,
        "audit_sample": 4,
        "reviewer": "scripted",
        "limits": {"max_attempts": 1000, "max_output_tokens": 10**6, "stale_batches": 10},
        "teacher": {
            "kind": "scripted",
            "served_name": "scripted",
            "model": "temper/scripted",
            "revision": "v1",
            "precision": "none",
        },
        "require_frozen_evaluation": False,
    }
    return Campaign.model_validate({**values, **changes})


def served(**changes: Any) -> dict[str, Any]:
    return {
        "served_name": "teacher",
        "model": "google/gemma-4-26B-A4B-it",
        "revision": "a" * 40,
        "precision": "fp8",
        **changes,
    }


def evaluation(*instructions: str) -> EvaluationIndex:
    return EvaluationIndex([("test", str(i), text) for i, text in enumerate(instructions)], "s")


# Two tasks with every outcome the first batch must tell apart
TASK_A, TASK_B = "ops/rollback_one/101", "ops/missing_service/7"


def script(task_id: str, name: str | None) -> tuple[Turn, ...] | None:
    """A golden solution, a named wrong policy, or None for an outage."""
    if name is None:
        return None
    domain, template, seed = task_id.split("/")
    compiled = load_domain(domain).compiled(template, int(seed))
    if name == "golden":
        return compiled.golden
    return next(wrong.turns for wrong in compiled.wrong if wrong.name == name)


SIX = {
    (TASK_A, 0): "golden",
    (TASK_A, 1): "golden",
    (TASK_A, 2): "touches_something_else",
    (TASK_B, 0): "golden",
    (TASK_B, 1): "calls_a_tool",
    (TASK_B, 2): None,
}


def six_attempts() -> tuple[Campaign, ScriptedSampler]:
    """The smallest batch: production quotas are off for this fixture only."""
    config = campaign(tasks=[TASK_A, TASK_B], quotas=None, target_verified=100, audit_every=100)
    scripts = {key: script(key[0], name) for key, name in SIX.items()}
    return config, ScriptedSampler(scripts=scripts)


@asynccontextmanager
async def opened(config: Campaign, directory: Path, **options: Any):
    options.setdefault("evaluation", evaluation())
    options.setdefault("sampler", ScriptedSampler())
    directory.mkdir(parents=True, exist_ok=True)
    async with open_campaign(config, directory, ROOT, **options) as run:
        yield run


def play(
    config: Campaign,
    directory: Path,
    look: Callable[[CampaignRun], Any] = lambda run: run.engine.ledger.fingerprint(),
    **options: Any,
) -> tuple[Outcome, Any]:
    """Run a campaign until it stops, then read something from its ledger."""
    batches = options.pop("max_batches", None)

    async def go():
        async with opened(config, directory, **options) as run:
            outcome = await run.run(batches)
            return outcome, look(run)

    return asyncio.run(go())
