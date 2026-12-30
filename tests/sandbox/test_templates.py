"""Catalogue size, coverage, and the properties that later plans rely on."""

import asyncio
import json
import re
from collections import Counter

import pytest
from support import ROOT
from temper_sandbox.core.domain import CALL_POLICY, Call
from temper_sandbox.core.errors import InternalToolError
from temper_sandbox.core.identity import sandbox_hash
from temper_sandbox.core.splits import RANGES, candidate_seeds
from temper_sandbox.coverage import measure_template
from temper_sandbox.domains import DOMAINS, TRAINING_DOMAINS, load_domain
from temper_sandbox.golden import fixture_path

KINDS = {
    "single": 3,
    "multi": 5,
    "parallel": 3,
    "direct": 3,
    "clarify": 2,
    "recover": 2,
    "distract": 2,
}


def split_for(name):
    return "heldout" if name == "pr_review" else "train"


@pytest.mark.parametrize("name", DOMAINS)
def test_catalogue(name):
    domain = load_domain(name)
    assert Counter(t.kind for t in domain.templates.values()) == KINDS
    assert len(domain.tools()) == 10


@pytest.mark.parametrize("name", DOMAINS)
def test_goldens_pass_and_every_wrong_policy_is_caught(name):
    """Different seeds from the ones in coverage.json."""
    domain, split = load_domain(name), split_for(name)
    seeds = [RANGES[split].start + offset for offset in (3, 4001)]

    async def run():
        return {
            template: await measure_template(domain, template, split, seeds, Counter())
            for template in domain.templates
        }

    results = asyncio.run(run())
    for template, row in results.items():
        assert row["unexpected_passes"] == [], template
        assert row["golden_passed"] == len(seeds), template
        assert row["wrong_policies_rejected"]["finished"] == len(seeds)
    assert sum(max(row["calls"]) >= 3 for row in results.values()) >= 6
    deep = [t for t in results if max(results[t]["calls"]) >= 3]
    assert any(domain.templates[t].kind in ("recover", "distract") for t in deep)
    for row in results.values():
        if row["kind"] == "recover":
            assert "error_recovery" in row["tags"]
        if row["kind"] == "parallel":
            assert "parallel" in row["tags"]


@pytest.mark.parametrize("name", DOMAINS)
def test_tasks_are_solvable_and_offer_a_choice(name):
    domain, split = load_domain(name), split_for(name)
    for template in domain.templates:
        seed = RANGES[split].start + 11
        task, compiled = domain.task(template, seed, split), domain.compiled(template, seed)
        used = {
            domain.qualified(item.tool)
            for turn in compiled.golden
            if not isinstance(turn, str)
            for item in turn
        }
        assert used <= set(task.tool_names)
        assert len(task.tool_names) >= 6
        mutating = {spec.name for spec in domain.tools() if spec.mutates}
        if task.call_policy == "must_call":
            assert mutating & set(task.tool_names), "a write must be possible to be avoided"
        assert task.call_policy == CALL_POLICY.get(domain.templates[template].kind, "must_call")


@pytest.mark.parametrize("name", DOMAINS)
def test_facts_vary_with_the_seed(name):
    domain, split = load_domain(name), split_for(name)
    start = RANGES[split].start
    for template in domain.templates:
        tasks = [domain.task(template, start + offset, split) for offset in range(30)]
        distinct = len({task.instruction for task in tasks})
        assert distinct >= 20, f"{template} has {distinct} different requests in 30 seeds"
        replies = Counter(domain.compiled(template, task.seed).golden[-1] for task in tasks)
        if domain.templates[template].kind != "clarify":
            assert max(replies.values()) <= 24, f"{template} nearly always has the same answer"


def windows(text, size=13):
    """The contamination rule of Plan 03: shared runs of 13 words."""
    words = re.findall(r"[\w.<>-]+", text.casefold())
    return {tuple(words[i : i + size]) for i in range(max(1, len(words) - size + 1))}


@pytest.mark.parametrize("name", TRAINING_DOMAINS)
def test_training_requests_do_not_overlap_evaluation_wording(name):
    domain = load_domain(name)
    for template in domain.templates:
        evaluation = set()
        for split in ("dev", "test"):
            for seed in candidate_seeds(name, template, split)[:5]:
                evaluation |= windows(domain.task(template, seed, split).instruction)
        for offset in range(20):
            instruction = domain.task(template, offset, "train").instruction
            assert not windows(instruction) & evaluation, f"{template}: {instruction}"


@pytest.mark.parametrize("name", DOMAINS)
def test_golden_fixtures_replay(name, replay_fixture):
    lines = fixture_path(name).read_text("utf-8").splitlines()
    assert len(lines) == 20
    assert replay_fixture(fixture_path(name)) == []


def test_stored_coverage_matches_the_current_code():
    report = json.loads((ROOT / "docs/results/m1/coverage.json").read_text("utf-8"))
    assert report["sandbox_hash"] == sandbox_hash(), "run python -m temper_sandbox.coverage again"
    totals = report["totals"]
    assert (totals["domains"], totals["tools"], totals["templates"]) == (6, 60, 120)
    assert totals["golden_passed"] == totals["golden_runs"]
    assert totals["mutation_coverage"] == 1.0


def test_a_task_that_is_already_solved_is_refused(monkeypatch):
    ops = load_domain("ops")
    template = ops.templates["restore_flag"]

    def solved(facts):
        case = template.build(facts)
        path = next(iter(case.writes))
        key = path.split(".")[1]
        facts_value = facts.table("flags")[key]["enabled"]
        return type(case)(**{**case.__dict__, "writes": {path: facts_value}})

    monkeypatch.setitem(
        ops.templates, "restore_flag", type(template)("restore_flag", "multi", solved)
    )
    with pytest.raises(InternalToolError, match="already done"):
        ops._compile("restore_flag", 101)


def test_a_golden_with_an_invalid_call_is_refused(monkeypatch):
    ops = load_domain("ops")
    template = ops.templates["service_health"]

    def broken(facts):
        case = template.build(facts)
        return type(case)(**{**case.__dict__, "plan": [[Call("get_health", {"id": 1})]]})

    monkeypatch.setitem(
        ops.templates, "service_health", type(template)("service_health", "single", broken)
    )
    with pytest.raises(InternalToolError, match="golden call is invalid"):
        ops._compile("service_health", 101)


def test_only_one_pull_request_fails_the_named_check():
    """The other one may fail the same check as its optional failure. Then both would be right."""
    domain = load_domain("pr_review")
    for seed in range(1_200_000, 1_200_300):
        compiled = domain.compiled("inspect_two_checks", seed)
        backend = domain.make_backend(seed)
        prs = backend.initial_state()["prs"]
        asked = [prs[item.args["pr_id"]]["checks"] for item in compiled.case.plan[0]]
        named = [
            n for n in set(asked[0]) | set(asked[1]) if f" {n} " in f" {compiled.instruction} "
        ]
        (check,) = named
        failing = [checks.get(check, {}).get("status") == "failed" for checks in asked]
        assert sorted(failing) == [False, True], seed
