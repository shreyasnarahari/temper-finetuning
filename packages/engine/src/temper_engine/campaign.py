"""Run a campaign: open its files, drive the graph, stop for audits and take snapshots."""

import asyncio
import json
import logging
import signal
from collections import Counter
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiosqlite
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from temper_sandbox.core.hashing import canonical_json
from temper_sandbox.core.identity import sandbox_hash

from .config import Campaign, ConfigError
from .engine import Engine, Sampler, TeacherSampler
from .graph import build_graph
from .llm import ChatEndpoint
from .nodes.audit import ASPECTS, AuditDecision, problems
from .nodes.propose import available, routed
from .overlap import EvaluationIndex, load_evaluation
from .remote import BranchStore
from .scripted import ScriptedSampler
from .snapshots import SnapshotError, push
from .store import GRAPH_FILE, LEDGER_FILE, Audit, Ledger, LedgerError, single_writer

log = logging.getLogger(__name__)

STEPS = 10_000_000  # LangGraph's step limit is no stop rule here; the campaign has its own


@dataclass
class Outcome:
    status: str  # "complete", "audit_pending", "paused" or a stop reason
    batches: int = 0
    detail: dict[str, Any] = field(default_factory=dict)


def approve_all(audit: Audit) -> dict[str, Any]:
    """The scripted reviewer. The configuration allows it for scripted teachers only."""
    checks = dict.fromkeys(ASPECTS, "pass")
    rows = [{"traj_id": t, "decision": "accept", "checks": checks} for t in audit.sample]
    return {"audit_id": audit.audit_id, "reviewer": "scripted", "rows": rows}


def evaluation_for(config: Campaign, root: Path) -> EvaluationIndex:
    index = load_evaluation(root, Path(config.evaluation), sandbox_hash())
    if config.require_frozen_evaluation and not index.frozen:
        raise ConfigError(
            f"{index.suite_id} is provisional. Freeze the evaluation suite first, because a new "
            "suite would invalidate every row that this campaign checks against it"
        )
    return index


@asynccontextmanager
async def graph_storage(path: Path) -> AsyncIterator[AsyncSqliteSaver]:
    """Checkpoints hold plain data, so unpacking any other type is refused."""
    async with aiosqlite.connect(path) as connection:
        serializer = JsonPlusSerializer(allowed_msgpack_modules=None)
        saver = AsyncSqliteSaver(connection, serde=serializer)
        await saver.setup()
        yield saver


@asynccontextmanager
async def teacher_sampler(
    config: Campaign, environment: dict[str, str] | None = None, **options: Any
) -> AsyncIterator[tuple[str, Sampler]]:
    """The role and sampler of whichever configured teacher is being served."""
    if config.teacher.kind == "scripted":
        yield "primary", ScriptedSampler()
        return
    values = {} if environment is None else {"environment": environment}
    endpoint = ChatEndpoint.from_environment(
        **values,
        concurrency=config.max_in_flight,
        stream=True,
        context=config.max_model_len,
        **options,
    )
    roles = {teacher.served_name: role for role, teacher in config.teachers().items()}
    if endpoint.model not in roles:
        raise ConfigError(f"{endpoint.model} is not a teacher of {config.campaign}")
    role = roles[endpoint.model]
    async with endpoint:
        await endpoint.verify(endpoint.model)
        yield role, TeacherSampler(endpoint, config.teachers()[role], config)


class CampaignRun:
    """One process working on one campaign directory."""

    def __init__(
        self,
        engine: Engine,
        directory: Path,
        remote: BranchStore | None = None,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.engine = engine
        self.directory = directory
        self.remote = remote
        self.stopping = False
        self.failed_uploads: list[str] = []
        self._clock = clock
        self._saved_commits = -1

    @property
    def thread(self) -> dict[str, Any]:
        name = f"{self.engine.config.campaign}-{self.engine.ledger.digest[:12]}"
        return {"configurable": {"thread_id": name}, "recursion_limit": STEPS}

    def request_stop(self) -> None:
        """Finish the graph step in progress, take a snapshot and leave."""
        self.stopping = True

    async def snapshot(self) -> dict[str, Any] | None:
        """Runs between graph steps, when nothing else writes.

        The local files are complete without it, so a failed upload is reported and tried again at
        the next interval. Stopping would only leave a paid server idle. A damaged copy does stop.
        """
        if self.remote is None:
            return None
        digest, hook = self.engine.ledger.digest, self.engine.hook
        try:
            saved = await asyncio.to_thread(push, self.directory, self.remote, digest, hook)
        except SnapshotError:
            raise
        except Exception as error:
            self.failed_uploads.append(f"{type(error).__name__}: {str(error)[:200]}")
            log.warning("snapshot upload failed: %s", self.failed_uploads[-1])
            return None
        self._saved_commits = self.engine.ledger.commits()
        return saved

    def _next_input(self, state: Any) -> tuple[Any, Audit | None]:
        """What the graph needs in order to go on, or the audit that a person must do first."""
        if not state.interrupts:
            return (None if state.next else {}), None
        ledger = self.engine.ledger
        audit = ledger.audit(state.interrupts[0].value["audit_id"])
        decision = ledger.decision(audit.audit_id)
        if decision is None and self.engine.config.reviewer == "scripted":
            decision = approve_all(audit)
        if decision is None:
            return None, audit
        return Command(resume=decision), None

    async def run(self, max_batches: int | None = None) -> Outcome:
        ledger = self.engine.ledger
        clock = self._clock or asyncio.get_running_loop().time
        batches, saved_at = 0, clock()
        async with graph_storage(self.directory / GRAPH_FILE) as saver:
            graph = build_graph(self.engine, saver)
            try:
                while True:
                    state = await graph.aget_state(self.thread)
                    self._reconcile(state.values)
                    value, waiting = self._next_input(state)
                    if waiting is not None:
                        detail = {"audit_id": waiting.audit_id, "sample": list(waiting.sample)}
                        return Outcome("audit_pending", batches, detail)
                    stream = graph.astream(
                        value, self.thread, stream_mode="updates", durability="sync"
                    )
                    stop: str | None = None
                    try:
                        async for update in stream:
                            if "propose_tasks" in update:
                                stop = update["propose_tasks"]["stop"]
                            if "persist" in update:
                                batches += 1
                                stop = update["persist"]["stop"]
                            if clock() - saved_at >= self.engine.config.backup_interval_seconds:
                                await self.snapshot()
                                saved_at = clock()
                            limit = max_batches is not None and batches >= max_batches
                            if self.stopping or (limit and "persist" in update):
                                return Outcome("paused", batches)
                    finally:
                        await stream.aclose()
                    if stop is not None:
                        ledger.check()
                        return Outcome(stop, batches, shortfall(self.engine))
            finally:
                if self._saved_commits != ledger.commits() or ledger.proposal(ledger.commits() + 1):
                    await self.snapshot()

    def _reconcile(self, values: dict[str, Any]) -> None:
        """The graph may lag behind the ledger, because committed batches are skipped."""
        sequence, commits = values.get("sequence", 0), self.engine.ledger.commits()
        if sequence > commits + 1:
            raise LedgerError(
                f"the graph is at batch {sequence} but the ledger holds {commits} commits; "
                "restore both files from the same snapshot"
            )


def shortfall(engine: Engine) -> dict[str, Any]:
    """Counts by reason, and what is still missing."""
    population = engine.population()
    hard = sorted(routed(engine))
    return {
        "accepted": len(population.rows),
        "target": population.target,
        "distinct_tasks": len({row.key.task_id for _, row in engine.ledger.accepted()}),
        "deficits": dict(sorted(population.deficits().items(), key=lambda item: -item[1])),
        "fullest_template": max(population.templates.values(), default=0),
        "template_cap": population.cap,
        "dispositions": engine.ledger.totals(),
        "reasons": {
            name: dict(list(counts.items())[:8])
            for name, counts in engine.ledger.reasons().items()
            if name not in ("accepted", "duplicate")
        },
        "templates_for_the_fallback_teacher": hard,
        "templates_available_now": len(available(engine)),
    }


def throughput(ledger: Ledger) -> dict[str, Any]:
    """Latency and queueing of the logged requests. Rates per billed hour need the job's ledger."""
    logs = ledger.request_logs()
    good = [log for log in logs if log["outcome"] == "ok"]

    def middle(name: str) -> float | None:
        values = sorted(log[name] for log in good if name in log)
        return round(values[len(values) // 2], 3) if values else None

    seconds = sum(log["total_seconds"] for log in good)
    return {
        "outcomes": dict(sorted(Counter(log["outcome"] for log in logs).items())),
        "finish_reasons": dict(
            sorted(Counter(str(log.get("finish_reason")) for log in good).items())
        ),
        "median_queue_seconds": middle("queue_seconds"),
        "median_first_token_seconds": middle("first_token_seconds"),
        "median_total_seconds": middle("total_seconds"),
        "output_tokens_per_request_second": round(
            sum(log["tokens_out"] for log in good) / seconds, 1
        )
        if seconds
        else None,
    }


@asynccontextmanager
async def open_campaign(
    config: Campaign,
    directory: Path,
    root: Path,
    *,
    sampler: Sampler | None = None,
    remote: BranchStore | None = None,
    evaluation: EvaluationIndex | None = None,
    hook: Callable[[str], None] = lambda name: None,
    clock: Callable[[], float] | None = None,
) -> AsyncIterator[CampaignRun]:
    evaluation = evaluation or evaluation_for(config, root)
    with single_writer(directory):
        ledger = Ledger(directory / LEDGER_FILE, config.campaign, config.identity(evaluation))
        try:
            if (state := ledger.integrity()) != "ok":
                raise LedgerError(f"the ledger is damaged: {state}")
            if sampler is not None:
                engine = Engine(config, ledger, evaluation, sampler, hook=hook)
                yield CampaignRun(engine, directory, remote, clock=clock)
                return
            async with teacher_sampler(config) as (role, served):
                engine = Engine(config, ledger, evaluation, served, role, hook)
                yield CampaignRun(engine, directory, remote, clock=clock)
        finally:
            ledger.close()


def stop_on_signals(run: CampaignRun) -> None:
    """The first signal ends the run cleanly, the second one kills it as usual."""
    loop = asyncio.get_running_loop()

    def stop(number: int) -> None:
        run.request_stop()
        loop.remove_signal_handler(number)

    for number in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(number, stop, number)


def audit_sheet(ledger: Ledger, audit: Audit) -> tuple[str, dict[str, Any]]:
    """A readable page and an empty decision form. Both hold private data."""
    lines = [f"# {audit.audit_id}", "", "Judge every row before opening the next sheet.", ""]
    rows = []
    for number, traj_id in enumerate(audit.sample, 1):
        envelope = ledger.envelope(traj_id)
        assert envelope.trajectory is not None
        task = envelope.task
        lines += [f"## {number}. `{traj_id}`", "", f"- Task: `{task.task_id}` ({task.call_policy})"]
        lines += [f"- Tools: {', '.join(task.tool_names)}", ""]
        for message in envelope.trajectory.messages:
            if message.role == "system":
                continue
            lines += [f"**{message.role}{f' · {message.name}' if message.name else ''}**", ""]
            if message.content:
                lines += ["```text", message.content.replace("```", "'''"), "```", ""]
            for call in message.tool_calls:
                lines += ["```text", f"{call.name} {canonical_json(call.arguments)}", "```", ""]
        rows.append(
            {
                "traj_id": traj_id,
                "decision": None,
                "checks": dict.fromkeys(ASPECTS),
                "defects": [],
                "note": "",
            }
        )
    form = {"audit_id": audit.audit_id, "reviewer": None, "rows": rows}
    return "\n".join(lines), form


class DecisionError(ValueError):
    """A filled-in form that cannot be used."""


def checked_decision(audit: Audit, form: dict[str, Any]) -> dict[str, Any]:
    """The decision in its one stored form."""
    if found := problems(audit, form):
        raise DecisionError("\n".join(found))
    return AuditDecision.model_validate(form).model_dump(mode="json")


def record_decision(ledger: Ledger, form: dict[str, Any]) -> bool:
    """Check a filled-in form and store it. Returns False if it was already stored."""
    audit = ledger.audit(str(form.get("audit_id")))
    return ledger.submit_decision(audit.audit_id, checked_decision(audit, form))


def write_sheet(ledger: Ledger, audit: Audit, directory: Path) -> tuple[Path, Path]:
    page, form = audit_sheet(ledger, audit)
    folder = directory / "audits"
    folder.mkdir(exist_ok=True)
    readable, blank = folder / f"{audit.audit_id}.md", folder / f"{audit.audit_id}.json"
    readable.write_text(page, "utf-8")
    if not blank.exists():  # a reviewer may already be filling it in
        blank.write_text(json.dumps(form, indent=2), "utf-8")
    return readable, blank
