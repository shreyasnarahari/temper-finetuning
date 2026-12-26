"""The shared sandbox harness: domains, scripted policies, replay and state assertions."""

import asyncio
from fnmatch import fnmatchcase

import pytest
from temper_sandbox.core.domain import SandboxDomain
from temper_sandbox.core.episode import run_attempt
from temper_sandbox.core.scripted import ScriptedPolicy
from temper_sandbox.core.state import changes
from temper_sandbox.core.storage import read_jsonl
from temper_sandbox.domains import load_domain
from temper_sandbox.golden import GoldenFixture, check


@pytest.fixture
def domain_factory():
    """A domain with empty caches, so nothing carries over from another example."""

    def build(name: str) -> SandboxDomain:
        domain = load_domain(name)
        domain.forget()
        return domain

    return build


@pytest.fixture
def scripted_policy():
    return ScriptedPolicy.of


@pytest.fixture
def play(scripted_policy):
    """Run a script on a task and return its envelope."""

    def run(domain, task, turns, **options):
        return asyncio.run(run_attempt(task, domain, scripted_policy(domain, turns), **options))

    return run


@pytest.fixture
def replay_fixture():
    return lambda path: [problem for f in read_jsonl(path, GoldenFixture) for problem in check(f)]


@pytest.fixture
def assert_unchanged():
    def compare(before, after, allowed_paths=()):
        touched = changes(before["state"], after["state"])
        extra = [p for p in touched if not any(fnmatchcase(p, a) for a in allowed_paths)]
        assert extra == [], f"unexpected changes: { {p: touched[p] for p in extra} }"

    return compare
