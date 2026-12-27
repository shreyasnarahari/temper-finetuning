"""Several attempts of one checkpoint at every training task, under keys that survive a restart.

The whole schedule, seeds included, is written before the server is contacted. Its digest, the task
and the slot name each attempt, so a restart can only fill holes. A finished slot never changes.
"""

import asyncio
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, PositiveInt
from temper_engine.dataset import MANIFEST, FileEntry, file_sha256, read_manifest, read_shard
from temper_engine.llm import GREEDY, ChatEndpoint, ChatPolicy, Decoding, RequestLog
from temper_engine.overlap import EvaluationIndex
from temper_engine.parsers import PARSER_VERSION, Family
from temper_sandbox.core.episode import run_attempt
from temper_sandbox.core.hashing import canonical_json, stable_hash
from temper_sandbox.core.identity import sandbox_hash
from temper_sandbox.core.records import Message, Policy, Task
from temper_sandbox.core.rng import derive_seed
from temper_sandbox.core.splits import require_trainable
from temper_sandbox.core.storage import AttemptEnvelope, dump_line
from temper_sandbox.domains import load_domain

from .families import TextFamily
from .render import inference_prompt
from .rows import MixError

LICENSE = "unlicensed-internal"
Status = Literal["pending", "in_flight", "retryable", "complete", "lost"]
RESOLVED = frozenset({"complete", "lost"})


class SampleError(RuntimeError):
    """The samples cannot be taken or used as configured."""


class Slot(NamedTuple):
    task_id: str
    number: int


class Schedule(BaseModel):
    """Everything that decides an attempt. Two schedules never share an output."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    parent: str  # base, adapter and precision, as in an evaluation run
    family: Family
    temperature: float = Field(ge=0)
    top_p: float = Field(gt=0, le=1)
    max_tokens: PositiveInt
    attempts: PositiveInt
    seed: int
    dataset_sha256: str
    adapter_sha256: str | None = None
    exclude: tuple[str, ...] = ()
    retries: int = 3
    sandbox: str = Field(default_factory=sandbox_hash)
    parser: int = PARSER_VERSION
    tasks: tuple[Task, ...] = Field(min_length=1)

    @property
    def revision(self) -> str:
        return stable_hash(self.model_dump(mode="json"))

    @property
    def decoding(self) -> Decoding:
        return Decoding(self.temperature, self.top_p, max_tokens=self.max_tokens)

    def slots(self) -> Iterator[tuple[Slot, int]]:
        """Every slot with its sampling seed."""
        for task in self.tasks:
            for number in range(self.attempts):
                seed = derive_seed(self.seed, "policy", task.task_id, str(number)) % 2**31
                yield Slot(task.task_id, number), seed


def eligible_tasks(
    dataset: Path, evaluation: EvaluationIndex, exclude: Iterable[str] = ()
) -> tuple[list[Task], Counter[str]]:
    """Distinct training tasks with a verified trajectory, sorted by ID, and why others are out."""
    manifest = read_manifest(dataset)
    dropped: Counter[str] = Counter()
    tasks: dict[str, Task] = {}
    banned = set(exclude)
    for entry in map(FileEntry.model_validate, manifest["files"]):
        if entry.kind != "traj":
            continue
        if file_sha256(dataset / entry.path) != entry.sha256:
            raise MixError(f"{entry.path} does not match its checksum")
        for record in read_shard(dataset, entry):
            task = record.task
            require_trainable(task)
            if task.task_id in tasks:
                dropped["another_trajectory_of_a_task"] += 1
            elif task.task_id in banned:
                dropped["excluded_by_name"] += 1
            elif evaluation.hits([Message(role="user", content=task.instruction)]):
                dropped["overlaps_evaluation"] += 1
            elif load_domain(task.domain).task(task.template, task.seed, task.split) != task:
                raise SampleError(f"{task.task_id} differs from what this sandbox builds")
            else:
                tasks[task.task_id] = task
    return [tasks[name] for name in sorted(tasks)], dropped


SCHEMA = """
CREATE TABLE IF NOT EXISTS schedule (
  id INTEGER PRIMARY KEY CHECK (id = 1), revision TEXT NOT NULL, document TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS slots (
  task_id TEXT NOT NULL, slot INTEGER NOT NULL, seed INTEGER NOT NULL, task_sha256 TEXT NOT NULL,
  PRIMARY KEY (task_id, slot));
CREATE TABLE IF NOT EXISTS handles (handle TEXT PRIMARY KEY, stopped INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS launches (
  number INTEGER PRIMARY KEY, task_id TEXT NOT NULL, slot INTEGER NOT NULL,
  handle TEXT NOT NULL REFERENCES handles, failure TEXT, detail TEXT,
  FOREIGN KEY (task_id, slot) REFERENCES slots);
CREATE INDEX IF NOT EXISTS launches_by_slot ON launches (task_id, slot);
CREATE TABLE IF NOT EXISTS requests (
  number INTEGER PRIMARY KEY, task_id TEXT NOT NULL, slot INTEGER NOT NULL,
  outcome TEXT NOT NULL, document TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS attempts (
  task_id TEXT NOT NULL, slot INTEGER NOT NULL, sha256 TEXT NOT NULL, envelope TEXT NOT NULL,
  PRIMARY KEY (task_id, slot), FOREIGN KEY (task_id, slot) REFERENCES slots);
CREATE TRIGGER IF NOT EXISTS attempts_are_never_edited BEFORE UPDATE ON attempts
  BEGIN SELECT RAISE(ABORT, 'attempt records are never edited'); END;
CREATE TRIGGER IF NOT EXISTS attempts_are_never_deleted BEFORE DELETE ON attempts
  BEGIN SELECT RAISE(ABORT, 'attempt records are never deleted'); END;
"""


class SampleStore:
    """One SQLite file per schedule, on a local disk."""

    def __init__(self, path: Path, schedule: Schedule | None = None, retries: int = 3) -> None:
        """Without a schedule the file must exist, and its own schedule is used."""
        if schedule is None and not path.exists():
            raise SampleError(f"{path} does not exist")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.retries = retries
        self._db = sqlite3.connect(path, isolation_level=None, timeout=30)
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(SCHEMA)
        saved = self._db.execute("SELECT revision, document FROM schedule").fetchone()
        if saved is None:
            if schedule is None:
                raise SampleError(f"{path} holds no schedule")
            with self._transaction():
                self._db.execute(
                    "INSERT INTO schedule VALUES (1, ?, ?)",
                    (schedule.revision, schedule.model_dump_json()),
                )
                digests = {
                    t.task_id: stable_hash(t.model_dump(mode="json")) for t in schedule.tasks
                }
                self._db.executemany(
                    "INSERT INTO slots VALUES (?, ?, ?, ?)",
                    [(*slot, seed, digests[slot.task_id]) for slot, seed in schedule.slots()],
                )
        elif schedule is not None and saved[0] != schedule.revision:
            raise SampleError(
                f"{path} holds schedule {saved[0][:12]}, not {schedule.revision[:12]}. Another "
                "checkpoint, decoding or task list needs a new file"
            )
        self.schedule = schedule or Schedule.model_validate_json(saved[1])
        self.tasks = {task.task_id: task for task in self.schedule.tasks}

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")

    # Clients. A slot belongs to the client that asked for it until that client is known to be gone.

    def open_handle(self, handle: str) -> None:
        found = self._db.execute("INSERT OR IGNORE INTO handles VALUES (?, 0)", (handle,))
        if not found.rowcount:
            raise SampleError(f"client {handle} was already used; every client needs its own name")

    def open_handles(self) -> list[str]:
        rows = self._db.execute("SELECT handle FROM handles WHERE stopped = 0 ORDER BY handle")
        return [name for (name,) in rows]

    def reconcile(self, handle: str) -> None:
        """Release the slots of a client that has stopped. Its finished slots stay finished."""
        found = self._db.execute("UPDATE handles SET stopped = 1 WHERE handle = ?", (handle,))
        if not found.rowcount:
            raise SampleError(f"no client {handle} ever used this file")

    # Slots

    def seeds(self) -> dict[Slot, int]:
        rows = self._db.execute("SELECT task_id, slot, seed FROM slots ORDER BY task_id, slot")
        return {Slot(task_id, slot): seed for task_id, slot, seed in rows}

    def completed(self) -> set[Slot]:
        return {Slot(*row) for row in self._db.execute("SELECT task_id, slot FROM attempts")}

    def statuses(self) -> dict[Slot, Status]:
        done = self.completed()
        stopped = dict(self._db.execute("SELECT handle, stopped FROM handles").fetchall())
        history: dict[Slot, list[tuple[str, str | None]]] = {}
        query = "SELECT task_id, slot, handle, failure FROM launches ORDER BY number"
        for task_id, slot, handle, failure in self._db.execute(query):
            history.setdefault(Slot(task_id, slot), []).append((handle, failure))

        def status(slot: Slot) -> Status:
            if slot in done:
                return "complete"
            launches = history.get(slot, [])
            if not launches:
                return "pending"
            failures = [failure for _, failure in launches if failure]
            if "context_overflow" in failures or len(failures) > self.retries:
                return "lost"  # asking again could not help, or has not helped often enough
            handle, failure = launches[-1]
            return "in_flight" if failure is None and not stopped[handle] else "retryable"

        return {slot: status(slot) for slot in self.seeds()}

    def todo(self) -> list[Slot]:
        return [s for s, status in self.statuses().items() if status in ("pending", "retryable")]

    def launch(self, slot: Slot, handle: str) -> int:
        found = self._db.execute(
            "INSERT INTO launches (task_id, slot, handle) VALUES (?, ?, ?)", (*slot, handle)
        )
        assert found.lastrowid is not None
        return found.lastrowid

    def log_request(self, slot: Slot, log: RequestLog) -> None:
        document = canonical_json({k: v for k, v in vars(log).items() if v is not None})
        self._db.execute(
            "INSERT INTO requests (task_id, slot, outcome, document) VALUES (?, ?, ?, ?)",
            (*slot, log.outcome, document),
        )

    def fail(self, launch: int, kind: str, detail: str) -> None:
        self._db.execute(
            "UPDATE launches SET failure = ?, detail = ? WHERE number = ?",
            (kind, detail[:500], launch),
        )

    def record(self, slot: Slot, envelope: AttemptEnvelope) -> bool:
        """Keep the first answer of a slot. A later one is ignored, whatever it says."""
        if envelope.trajectory is None:
            raise SampleError(f"{slot} has no trajectory to store")
        expected = (slot.task_id, self.schedule.parent, slot.number)
        if (envelope.task.task_id, envelope.model_id, envelope.sample_index) != expected:
            raise SampleError(f"an attempt of another task, checkpoint or slot was sent to {slot}")
        text = dump_line(envelope)
        found = self._db.execute(
            "INSERT OR IGNORE INTO attempts VALUES (?, ?, ?, ?)",
            (*slot, stable_hash(envelope.model_dump(mode="json")), text),
        )
        return found.rowcount == 1

    def attempts(self) -> dict[Slot, AttemptEnvelope]:
        rows = self._db.execute(
            "SELECT task_id, slot, envelope FROM attempts ORDER BY task_id, slot"
        )
        return {Slot(t, n): AttemptEnvelope.model_validate_json(text) for t, n, text in rows}

    def digest(self) -> str:
        """Over all finished slots in order. Equal digests mean equal outputs."""
        rows = self._db.execute("SELECT task_id, slot, sha256 FROM attempts ORDER BY task_id, slot")
        return stable_hash([list(row) for row in rows])

    def resolved_tasks(self) -> list[str]:
        """Tasks in which every slot has an answer or was given up."""
        by_task: dict[str, set[Status]] = {}
        for slot, status in self.statuses().items():
            by_task.setdefault(slot.task_id, set()).add(status)
        return [name for name, found in by_task.items() if found <= RESOLVED]

    def launches(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM launches").fetchone()[0]


PolicyFactory = Callable[[Slot, int, Callable[[RequestLog], None]], Policy]


def endpoint_policies(endpoint: ChatEndpoint, schedule: Schedule) -> PolicyFactory:
    return lambda slot, seed, observe: ChatPolicy(
        endpoint, schedule.family, schedule.decoding, seed, observe
    )


async def sample(
    store: SampleStore,
    make_policy: PolicyFactory,
    handle: str,
    *,
    concurrency: int = 64,
    tasks: int | None = None,
) -> int:
    """Fill the open slots of the first `tasks` tasks. Returns how many slots were asked for.

    Every attempt gets a fresh backend. A failed request says nothing about the model, so it leaves
    the slot open instead of counting as a wrong answer.
    """
    names = {task.task_id for task in store.schedule.tasks[:tasks]}
    seeds = store.seeds()
    todo = [slot for slot in store.todo() if slot.task_id in names]
    store.open_handle(handle)
    limit = asyncio.Semaphore(concurrency)
    namespace = f"policy/{store.schedule.revision}"

    async def attempt(slot: Slot) -> None:
        async with limit:
            task = store.tasks[slot.task_id]
            launch = store.launch(slot, handle)
            policy = make_policy(slot, seeds[slot], lambda log: store.log_request(slot, log))
            envelope = await run_attempt(
                task,
                load_domain(task.domain),
                policy,
                model_id=store.schedule.parent,
                sample_index=slot.number,
                source="policy",
                license=LICENSE,
                engine_version=f"temper-train/{PARSER_VERSION}",
                namespace=namespace,
            )
            if envelope.status == "incomplete":
                detail = envelope.failure or ""
                overflow = detail.startswith("ContextOverflowError")
                store.fail(launch, "context_overflow" if overflow else "transport", detail)
            else:
                store.record(slot, envelope)

    async with asyncio.TaskGroup() as group:
        for slot in todo:
            group.create_task(attempt(slot))
    store.reconcile(handle)
    return len(todo)


def report(
    store: SampleStore,
    *,
    seconds: float | None = None,
    hourly_usd: float | None = None,
    previous: set[Slot] | None = None,
) -> dict[str, Any]:
    """What the finished slots say. Only tasks with an answer in every slot enter the histogram."""
    statuses = store.statuses()
    attempts = store.attempts()
    per_task: dict[str, list[bool]] = {}
    calls = invalid = tokens_in = tokens_out = 0
    endings: Counter[str] = Counter()
    for slot, envelope in attempts.items():
        trajectory = envelope.trajectory
        assert trajectory is not None
        per_task.setdefault(slot.task_id, []).append(trajectory.verdict.success)
        malformed = envelope.termination == "malformed_reply"
        calls += sum(len(message.tool_calls) for message in trajectory.messages) + malformed
        invalid += trajectory.verdict.invalid_calls
        tokens_in += trajectory.tokens_in
        tokens_out += trajectory.tokens_out
        endings[envelope.termination or ""] += 1
    size = store.schedule.attempts
    full = {name: sum(found) for name, found in per_task.items() if len(found) == size}
    histogram = Counter(full.values())
    if sum(histogram.values()) != len(full):
        raise SampleError("the histogram does not add up to the fully sampled tasks")
    mixed = sum(count for wins, count in histogram.items() if 0 < wins < size)
    document: dict[str, Any] = {
        "schedule": store.schedule.revision,
        "parent": store.schedule.parent,
        "tasks": len(store.tasks),
        "slots": dict(sorted(Counter(statuses.values()).items())),
        "launches": store.launches(),
        "repeated_launches": store.launches()
        - sum(status != "pending" for status in statuses.values()),
        "fully_sampled_tasks": len(full),
        "successes_per_task": {str(wins): histogram[wins] for wins in range(size + 1)},
        "mixed_tasks": mixed,
        "endings": dict(sorted(endings.items())),
        "invalid_calls": {"count": invalid, "total": calls},
        "tokens": {"in": tokens_in, "out": tokens_out},
        "outputs_sha256": store.digest(),
    }
    if seconds:
        # Quality is cumulative. Only this client's new work belongs to its timed window.
        new = attempts.keys() - (previous or set())
        completed = len({slot.task_id for slot in new} & full.keys())
        document["attempts_per_minute"] = round(len(new) / seconds * 60, 1)
        if hourly_usd is not None:
            cost = seconds / 3600 * hourly_usd
            document["usd"] = round(cost, 4)
            document["usd_per_task"] = round(cost / completed, 6) if completed else None
    return document


# Is the server really running the selected checkpoint?


class LoadingTrace(BaseModel):
    """One greedy dev episode of the selected checkpoint, recorded when it was scored in M4."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    base: str  # repository@revision
    adapter: str | None  # run@revision; None means that the adapter was switched off
    prompt_ids_sha256: str
    declarations_sha256: str
    terminators: tuple[str, ...]
    replies: tuple[str, ...] = Field(min_length=1)


def loading_problems(recorded: LoadingTrace, live: LoadingTrace) -> list[str]:
    """Differences that mean another model, adapter or prompt. Empty when the server is right."""
    found = [
        f"the {label} trace comes from the bare base model, not from the adapter"
        for label, trace in (("recorded", recorded), ("live", live))
        if trace.adapter is None
    ]
    for name in LoadingTrace.model_fields:
        left, right = getattr(recorded, name), getattr(live, name)
        if left != right:
            found.append(f"{name}: recorded {left!r}, live {right!r}")
    return found


async def observe_server(
    endpoint: ChatEndpoint, family: TextFamily, base: str, task: Task
) -> LoadingTrace:
    """Ask a running server the same task greedily, and note everything that identifies it."""
    parser = family.spec.parser
    if parser is None:
        raise SampleError(f"{family.spec.name} has no parser")
    card = (await endpoint.models())[endpoint.model]
    # temper-eval serve-adapter puts the adapter into a directory named run@revision.
    adapter = Path(card["root"]).name if card.get("parent") else None
    domain = load_domain(task.domain)
    tools = [spec for spec in domain.tools() if spec.name in set(task.tool_names)]
    opening = [
        Message(role="system", content=domain.system_prompt),
        Message(role="user", content=task.instruction),
    ]
    policy = ChatPolicy(endpoint, parser, GREEDY)
    body = policy.request(opening, tools)
    served = (await endpoint.tokenize(body))["tokens"]
    text = inference_prompt(family, opening, tools)
    ours = family.tokenizer.encode(text, add_special_tokens=False).ids
    if served != ours:
        raise SampleError("the server builds another prompt than the training code")
    envelope = await run_attempt(task, domain, policy, model_id="loading-test")
    if envelope.trajectory is None:
        raise SampleError(f"the loading test got no answer: {envelope.failure}")
    return LoadingTrace(
        task_id=task.task_id,
        base=base,
        adapter=adapter,
        prompt_ids_sha256=stable_hash(served),
        declarations_sha256=stable_hash(body["tools"]),
        terminators=family.spec.terminators,
        replies=tuple(envelope.raw_turns),
    )


def dataset_digest(dataset: Path) -> str:
    return file_sha256(dataset / MANIFEST)


def make_schedule(tasks: Sequence[Task], **settings: Any) -> Schedule:
    return Schedule(tasks=tuple(sorted(tasks, key=lambda task: task.task_id)), **settings)
