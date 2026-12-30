"""Score one served model on the frozen suites, resuming where the last run stopped."""

import asyncio
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field
from temper_engine.llm import GREEDY, SAMPLED, ChatEndpoint, ChatPolicy, Decoding
from temper_engine.parsers import PARSER_VERSION, Family
from temper_sandbox.core.domain import SandboxDomain
from temper_sandbox.core.episode import run_attempt
from temper_sandbox.core.errors import UnusableSeedError
from temper_sandbox.core.records import Policy, Task
from temper_sandbox.core.splits import candidate_seeds
from temper_sandbox.domains import DOMAINS, load_domain

from .results import Key, Mode, ResultStore, expected_keys, summarize
from .suites import SuiteFile

REPORTED = ("test", "heldout")
TRANSPORT_RETRIES = 3

PolicyFactory = Callable[[Decoding, int], Policy]


class Checkpoint(BaseModel):
    """One training step, independent of the base and export repository revisions."""

    model_config = ConfigDict(frozen=True)
    stage: Literal["sft", "dpo", "grpo"]
    run: str
    step: int = Field(gt=0)
    revision: str = Field(pattern=r"^[0-9a-f]{32}(?:[0-9a-f]{8})?$")
    adapter_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ModelRun(BaseModel):
    """Everything that identifies what was scored."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    stage: Literal["base", "sft", "dpo", "grpo", "export"]
    model: str
    revision: str = Field(pattern=r"^[0-9a-f]{32}(?:[0-9a-f]{8})?$")
    tokenizer_revision: str = Field(pattern=r"^[0-9a-f]{32}(?:[0-9a-f]{8})?$")
    adapter: str | None = None
    checkpoints: tuple[Checkpoint, ...] = ()
    origin: str | None = None
    family: Family
    precision: Literal["bf16", "fp8", "awq", "q8_0", "q4_k_m"]
    serve_job: str

    @property
    def model_id(self) -> str:
        adapter = f"+{self.adapter}" if self.adapter else ""
        return f"{self.model}@{self.revision}{adapter}#{self.precision}"

    def identity(self, suite: SuiteFile) -> dict[str, str]:
        return {
            "run_id": self.run_id,
            "model_id": self.model_id,
            "tokenizer_revision": self.tokenizer_revision,
            "parser": f"{self.family}-v{PARSER_VERSION}",
            "suite_id": suite.suite_id,
            "sandbox_hash": suite.sandbox_hash,
        }


def _trained(row: dict[str, Any], root: Path) -> dict[str, Any] | None:
    """A selected adapter on its base. The pins stay in the export config, where M7 reads them."""
    config = yaml.safe_load((root / row.pop("export")).read_text("utf-8"))
    index = next(i for i, a in enumerate(config["adapters"]) if a["stage"] == row["stage"])
    adapter = config["adapters"][index]
    if adapter["revision"] is None:
        return None
    base = config["base"]
    return {
        **row,
        "model": base["repository"],
        "origin": f"{base['repository']}@{base['revision']}",
        "checkpoints": config["adapters"][: index + 1],
        "revision": base["revision"],
        "tokenizer_revision": base["revision"],
        "adapter": f"{adapter['run']}@{adapter['revision']}",
    }


def load_matrix(path: Path, root: Path = Path()) -> list[ModelRun]:
    """Everything in the file that can be scored now. Rows without a pinned revision are not."""
    document = yaml.safe_load(path.read_text("utf-8"))
    if "staged" in document:
        from .exports import load_grid, staged_runs

        return list(staged_runs(load_grid(path), root).values())
    rows = [_trained(row, root) if "export" in row else row for row in document["runs"]]
    runs = [ModelRun.model_validate(row) for row in rows if row is not None]
    if len({run.run_id for run in runs}) != len(runs):
        raise ValueError("run IDs must be unique")
    return runs


@dataclass(frozen=True)
class Progress:
    expected: int
    completed: int
    missing: tuple[Key, ...]


def required(
    suite: SuiteFile, root: Path, names: tuple[str, ...], greedy_only: bool = False
) -> dict[Key, tuple[str, Task]]:
    """Every attempt that a complete scorecard needs. Dev tasks get one greedy attempt."""
    protocol = suite.protocol
    found: dict[Key, tuple[str, Task]] = {}
    for name in names:
        tasks = {task.task_id: task for task in suite.tasks(root, name)}
        sampled = 0 if greedy_only or name == "dev" else protocol["sampled_attempts"]
        for key in expected_keys(tasks, protocol["greedy_attempts"], sampled):
            found[key] = (name, tasks[key[0]])
    return found


def _usable(domain: SandboxDomain, template: str, seeds: Iterable[int]) -> Iterator[Task]:
    for seed in seeds:
        try:
            yield domain.task(template, seed, "pilot")
        except UnusableSeedError:
            continue


def pilot(per_template: int = 1) -> dict[Key, tuple[str, Task]]:
    """Greedy attempts on pilot seeds, for judging difficulty before the suites are frozen."""
    found: dict[Key, tuple[str, Task]] = {}
    for name in DOMAINS:
        domain = load_domain(name)
        for template in sorted(domain.templates):
            usable = _usable(domain, template, candidate_seeds(name, template, "pilot"))
            for task in islice(usable, per_template):
                found[task.task_id, "greedy", 0] = ("pilot", task)
    return found


async def score(
    run: ModelRun,
    suite: SuiteFile,
    root: Path,
    store: ResultStore,
    make_policy: PolicyFactory,
    *,
    suites: tuple[str, ...] = REPORTED,
    wanted: dict[Key, tuple[str, Task]] | None = None,
    concurrency: int = 64,
    limit: int | None = None,
) -> Progress:
    """Run every missing attempt. A transport failure is retried and never counted as wrong."""
    if wanted is None:
        wanted = required(suite, root, suites)
    done = {row.key for row in store.rows()}
    todo = sorted(wanted.keys() - done)[:limit]
    slots = asyncio.Semaphore(concurrency)
    seeds = suite.protocol["sample_seeds"]

    async def attempt(key: Key) -> None:
        _, mode, slot = key
        name, task = wanted[key]
        decoding = GREEDY if mode == "greedy" else SAMPLED[run.family]
        seed = 0 if mode == "greedy" else seeds[slot]
        # Greedy is sample 0 and the reliability samples are 1 to 3, so every trajectory ID differs.
        index = 0 if mode == "greedy" else slot + 1
        async with slots:
            for _ in range(TRANSPORT_RETRIES):
                envelope = await run_attempt(
                    task,
                    load_domain(task.domain),
                    make_policy(decoding, seed),
                    model_id=run.model_id,
                    sample_index=index,
                    engine_version=f"temper-eval/{PARSER_VERSION}",
                    namespace=f"eval/{suite.suite_id}",
                )
                if envelope.status == "scored":
                    row = summarize(
                        envelope,
                        suite_id=suite.suite_id,
                        suite=name,
                        mode=mode,
                        slot=slot,
                        seed=seed,
                    )
                    store.add(row, envelope)
                    return

    async with asyncio.TaskGroup() as group:
        for key in todo:
            group.create_task(attempt(key))
    finished = {row.key for row in store.rows()} & wanted.keys()
    return Progress(len(wanted), len(finished), tuple(sorted(wanted.keys() - finished)))


def endpoint_policies(endpoint: ChatEndpoint, family: Family) -> PolicyFactory:
    """A model that fills its context has failed the task. Asking again would end the same way."""
    return lambda decoding, seed: ChatPolicy(
        endpoint, family, decoding, seed, overflow_is_a_reply=True
    )


def store_path(directory: Path, run: ModelRun, suite: SuiteFile, purpose: str = "") -> Path:
    if run.stage == "export" and not purpose:
        purpose = run.revision[:12]  # a rebuilt artifact keeps the results of the old one
    suffix = f"-{purpose}" if purpose else ""
    return directory / suite.suite_id / f"{run.run_id}{suffix}.sqlite"


def describe(run: ModelRun, progress: Progress) -> dict[str, Any]:
    return {
        "run_id": run.run_id,
        "expected": progress.expected,
        "completed": progress.completed,
        "missing": len(progress.missing),
    }


__all__ = ["Mode", "ModelRun", "Progress", "load_matrix", "required", "score", "store_path"]
