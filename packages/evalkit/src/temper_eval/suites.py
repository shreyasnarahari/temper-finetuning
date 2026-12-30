"""Build and validate the frozen task lists.

The suite ID is a digest of everything that decides a score: the split algorithm, seed ranges,
sandbox code, protocol and task files. Nobody has to remember to change it.
"""

import asyncio
import hashlib
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict
from temper_sandbox.core.domain import MAX_STEPS
from temper_sandbox.core.episode import replay, run_attempt
from temper_sandbox.core.errors import UnusableSeedError
from temper_sandbox.core.hashing import stable_hash
from temper_sandbox.core.identity import sandbox_hash
from temper_sandbox.core.records import Split, Task
from temper_sandbox.core.scripted import ScriptedPolicy
from temper_sandbox.core.splits import ALGORITHM, RANGES, candidate_seeds, require_split
from temper_sandbox.core.storage import read_jsonl, write_jsonl
from temper_sandbox.domains import HELDOUT_DOMAIN, TRAINING_DOMAINS, load_domain

PER_TEMPLATE: dict[Split, int] = {"dev": 1, "test": 3, "heldout": 5}
EXPECTED: dict[Split, int] = {"dev": 100, "test": 300, "heldout": 100}
PROTOCOL = {
    "max_steps": MAX_STEPS,
    "greedy_attempts": 1,
    "sampled_attempts": 3,
    "sample_seeds": [101, 202, 303],
    "max_tokens_per_turn": 1024,
}


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TaskFile(_Section):
    path: str
    count: int
    sha256: str
    per_domain: dict[str, int]
    per_policy: dict[str, int]
    per_tag: dict[str, int]


class PinnedFile(_Section):
    path: str
    sha256: str


class SuiteFile(_Section):
    suite_id: str
    # Provisional until all three base models have been probed on the pilot seeds.
    status: Literal["provisional", "frozen"]
    split_algorithm: str
    seed_ranges: dict[str, tuple[int, int]]
    sandbox_hash: str
    protocol: dict[str, Any]
    suites: dict[str, TaskFile]
    external: PinnedFile
    instruction_index: PinnedFile

    def tasks(self, root: Path, name: str) -> list[Task]:
        return read_jsonl(root / self.suites[name].path, Task)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seed_ranges() -> dict[str, tuple[int, int]]:
    return {name: (seeds.start, seeds.stop - 1) for name, seeds in RANGES.items()}


def suite_id(digests: dict[str, str]) -> str:
    identity = [ALGORITHM, seed_ranges(), sandbox_hash(), PROTOCOL, digests]
    return f"m1-{stable_hash(identity)[:12]}"


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def select(split: Split, taken: set[str]) -> list[Task]:
    """The first candidates of each template, skipping any text that was already used."""
    domains = (HELDOUT_DOMAIN,) if split == "heldout" else TRAINING_DOMAINS
    chosen: list[Task] = []
    for name in domains:
        domain = load_domain(name)
        for template in sorted(domain.templates):
            found = 0
            for seed in candidate_seeds(name, template, split):
                if found == PER_TEMPLATE[split]:
                    break
                try:
                    task = domain.task(template, seed, split)
                except UnusableSeedError:
                    continue
                text = normalize(task.instruction)
                if text not in taken:
                    taken.add(text)
                    chosen.append(task)
                    found += 1
            if found < PER_TEMPLATE[split]:
                raise RuntimeError(f"{name}/{template} has too few distinct tasks for {split}")
    return sorted(chosen, key=lambda task: task.task_id)


def _describe(root: Path, path: Path, tasks: list[Task]) -> TaskFile:
    return TaskFile(
        path=path.relative_to(root).as_posix(),
        count=len(tasks),
        sha256=file_sha256(path),
        per_domain=dict(sorted(Counter(t.domain for t in tasks).items())),
        per_policy=dict(sorted(Counter(t.call_policy for t in tasks).items())),
        per_tag=dict(sorted(Counter(tag for t in tasks for tag in t.tags).items())),
    )


def build(root: Path, directory: Path, external: Path, index: Path) -> SuiteFile:
    """Write task files and suites.yaml. Refuses to replace a frozen suite."""
    target = directory / "suites.yaml"
    if target.exists() and load(target).status == "frozen":
        raise RuntimeError(f"{target} is frozen; build a new version in another directory")
    (directory / "tasks").mkdir(parents=True, exist_ok=True)
    taken: set[str] = set()
    files = {}
    for split in EXPECTED:
        tasks = select(split, taken)
        path = directory / "tasks" / f"{split}.jsonl"
        write_jsonl(path, tasks)
        files[split] = _describe(root, path, tasks)

    def pinned(path: Path) -> PinnedFile:
        return PinnedFile(path=path.relative_to(root).as_posix(), sha256=file_sha256(path))

    suite = SuiteFile(
        suite_id=suite_id({name: entry.sha256 for name, entry in files.items()}),
        status="provisional",
        split_algorithm=ALGORITHM,
        seed_ranges=seed_ranges(),
        sandbox_hash=sandbox_hash(),
        protocol=PROTOCOL,
        suites=files,
        external=pinned(external),
        instruction_index=pinned(index),
    )
    text = yaml.safe_dump(suite.model_dump(mode="json"), sort_keys=False)
    target.write_text("# Written by temper-eval build-suites. Do not edit.\n" + text, "utf-8")
    return suite


def load(path: Path) -> SuiteFile:
    return SuiteFile.model_validate(yaml.safe_load(path.read_text("utf-8")))


async def _golden_problems(task: Task) -> list[str]:
    domain = load_domain(task.domain)
    if domain.task(task.template, task.seed, task.split) != task:
        return [f"{task.task_id}: the sandbox now builds a different task"]
    script = domain.compiled(task.template, task.seed).golden
    envelope = await run_attempt(task, domain, ScriptedPolicy.of(domain, script))
    assert envelope.trajectory is not None
    if not envelope.trajectory.verdict.success or not replay(envelope, domain).matches:
        return [f"{task.task_id}: the golden solution no longer passes"]
    return []


async def problems(root: Path, suite: SuiteFile) -> list[str]:
    """Every reason why scores against this suite could not be trusted."""
    found: list[str] = []
    if suite.sandbox_hash != sandbox_hash():
        found.append("the sandbox code changed; build a new suite and score every model again")
    if suite.split_algorithm != ALGORITHM or suite.protocol != PROTOCOL:
        found.append("the split algorithm or protocol changed")
    if suite.seed_ranges != seed_ranges():
        found.append("the seed ranges changed")
    if suite.suite_id != suite_id({name: entry.sha256 for name, entry in suite.suites.items()}):
        found.append("the suite ID does not match its contents")
    for pinned in (suite.external, suite.instruction_index):
        path = root / pinned.path
        if not path.exists() or file_sha256(path) != pinned.sha256:
            found.append(f"{pinned.path} is missing or changed")
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    for name, count in EXPECTED.items():
        entry = suite.suites[name]
        path = root / entry.path
        if not path.exists() or file_sha256(path) != entry.sha256:
            found.append(f"{entry.path} is missing or changed")
            continue
        tasks = suite.tasks(root, name)
        if len(tasks) != count or _describe(root, path, tasks) != entry:
            found.append(f"{name}: counts do not match the manifest")
        for task in tasks:
            if task.split != name:
                found.append(f"{task.task_id} is labelled {task.split} inside {name}")
            try:
                require_split(task.domain, task.split, task.seed)
            except ValueError as error:
                found.append(f"{task.task_id}: {error}")
                continue
            text = normalize(task.instruction)
            if task.task_id in seen_ids or text in seen_texts:
                found.append(f"{task.task_id} repeats an earlier task or instruction")
            seen_ids.add(task.task_id)
            seen_texts.add(text)
            found += await _golden_problems(task)
    return found


def validate(root: Path, path: Path) -> list[str]:
    return asyncio.run(problems(root, load(path)))
