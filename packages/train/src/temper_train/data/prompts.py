"""GRPO prompts: verified training trajectories, cut before each assistant turn."""

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from temper_engine.dataset import (
    FileEntry,
    file_sha256,
    ids_sha256,
    read_manifest,
    read_shard,
    write_manifest,
    write_shards,
)
from temper_engine.derived import DecisionKind, PromptRow
from temper_engine.overlap import EvaluationIndex
from temper_sandbox.core.episode import replay
from temper_sandbox.core.hashing import stable_hash
from temper_sandbox.core.identity import sandbox_hash
from temper_sandbox.core.records import Message
from temper_sandbox.core.splits import require_trainable
from temper_sandbox.core.state import StateBackend
from temper_sandbox.core.storage import AttemptEnvelope
from temper_sandbox.domains import load_domain

from ..progress import Evidence, Oracle, execute, oracle_for
from .families import TextFamily
from .pairs import essence
from .render import RenderError, inference_prompt
from .rows import MixError


def prompt_ids(family: TextFamily, row: PromptRow) -> list[int]:
    """Exactly what the server would feed the model before this turn."""
    names = set(row.task.tool_names)
    tools = [spec for spec in load_domain(row.task.domain).tools() if spec.name in names]
    text = inference_prompt(family, row.prefix, tools)
    return family.tokenizer.encode(text, add_special_tokens=False).ids


@dataclass
class Cut:
    rows: list[PromptRow] = field(default_factory=list)
    dropped: Counter[str] = field(default_factory=Counter)
    support: defaultdict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    too_long: Counter[str] = field(default_factory=Counter)  # by domain and depth
    seen: set[str] = field(default_factory=set)


def _kind(
    row: AttemptEnvelope,
    oracle: Oracle | None,
    evidence: Evidence,
    backend: StateBackend,
    erred: bool,
) -> DecisionKind | None:
    """What the state asks for now, whatever the teacher did next. None when nobody can tell."""
    policy = row.task.call_policy
    if policy != "must_call":
        return "direct" if policy == "no_call" else "clarify"
    if oracle is None:
        return None
    if not oracle.open_writes(backend.world.state) and not oracle.open_needs(evidence):
        return "final"
    if not oracle.attainable(evidence, backend):
        return None
    return "recovery" if erred else "call"


def cut(
    record: AttemptEnvelope,
    into: Cut,
    evaluation: EvaluationIndex,
    family: TextFamily,
    limit: int,
) -> None:
    """Every usable decision of one trajectory. A prefix is dropped whole or kept whole."""
    trajectory, task = record.trajectory, record.task
    assert trajectory is not None
    require_trainable(task)
    domain = load_domain(task.domain)
    if not trajectory.verdict.success or not replay(record, domain).matches:
        raise MixError(f"{trajectory.traj_id} is not a verified success")
    label = f"{task.domain}/{task.template}"
    oracle = oracle_for(task)
    backend, evidence, erred = domain.make_backend(task.seed), Evidence(), False
    backend.expose(task.tool_names)
    # Thinking is never shown to a model again, so it is not kept either.
    messages = [message.model_copy(update={"thinking": None}) for message in trajectory.messages]
    turns = [i for i, message in enumerate(messages) if message.role == "assistant"]
    for depth, at in enumerate(turns):
        prefix = messages[:at]
        kind = _kind(record, oracle, evidence, backend, erred)
        identity = stable_hash(["prompt", task.task_id, [essence(m) for m in prefix]])
        if kind is None:
            into.support[label]["skipped"] += 1
            into.dropped["no_reliable_predicate"] += 1
        elif identity in into.seen:
            into.dropped["same_prefix"] += 1
        else:
            into.seen.add(identity)
            row = PromptRow(
                prompt_id=identity,
                traj_id=trajectory.traj_id,
                source=trajectory.source,
                license=trajectory.license,
                task=task,
                kind=kind,
                decision_index=depth,
                prefix=prefix,
                state_sha256=backend.digest(),
                sandbox_hash=sandbox_hash(),
                tokens=1,
                reference={
                    "optimal_steps": task.optimal_steps,
                    "steps_left": task.max_steps - depth,
                    "teacher_calls": [call.name for call in messages[at].tool_calls],
                },
            )
            reason = _keep(row, into, evaluation, family, limit)
            into.support[label]["skipped" if reason else "supported"] += 1
            if reason:
                into.dropped[reason] += 1
        backend.turn += 1
        done = [execute(domain, backend, call) for call in messages[at].tool_calls]
        erred = any(item.event.outcome != "ok" for item in done)
        for item in done:
            evidence.add(item)


def _keep(
    row: PromptRow, into: Cut, evaluation: EvaluationIndex, family: TextFamily, limit: int
) -> str | None:
    try:
        tokens = len(prompt_ids(family, row))
    except RenderError as error:
        return f"unrenderable:{error.reason}"
    if tokens > limit:
        into.too_long[f"{row.task.domain}, turn {row.decision_index + 1}"] += 1
        return "too_long"
    if evaluation.hits(row.prefix):
        return "overlaps_evaluation"
    into.rows.append(row.model_copy(update={"tokens": tokens}))
    return None


def cut_all(
    records: Iterable[AttemptEnvelope],
    evaluation: EvaluationIndex,
    family: TextFamily,
    limit: int,
) -> Cut:
    into = Cut()
    for record in records:
        cut(record, into, evaluation, family, limit)
    return into


def choose(rows: Sequence[PromptRow], count: int, per_template: int, seed: int) -> list[PromptRow]:
    """Spread over domains and kinds of decision. The order depends only on the seed."""
    queues: defaultdict[tuple[str, str], list[PromptRow]] = defaultdict(list)
    for row in sorted(rows, key=lambda r: stable_hash([seed, "prompt", r.prompt_id])):
        queues[row.task.domain, row.kind].append(row)
    templates: Counter[str] = Counter()
    taken: list[PromptRow] = []
    while queues and len(taken) < count:
        for key in sorted(queues):
            queue = queues[key]
            row = None
            while queue and row is None:
                row = queue.pop(0)
                if templates[f"{row.task.domain}/{row.task.template}"] >= per_template:
                    row = None
            if row is None:
                del queues[key]
            elif len(taken) < count:
                templates[f"{row.task.domain}/{row.task.template}"] += 1
                taken.append(row)
    return sorted(taken, key=lambda r: stable_hash([seed, "prompt", r.prompt_id]))


def summarize(found: Cut, rows: Sequence[PromptRow]) -> dict[str, Any]:
    def count(values: Iterable[Any]) -> dict[str, int]:
        return dict(sorted(Counter(map(str, values)).items()))

    support = {name: dict(sorted(tally.items())) for name, tally in sorted(found.support.items())}
    return {
        "prompts": len(rows),
        "ids_sha256": ids_sha256([row.prompt_id for row in rows]),
        "eligible": len(found.rows),
        "kinds": count(row.kind for row in rows),
        "domains": count(row.task.domain for row in rows),
        "depths": count(row.decision_index + 1 for row in rows),
        "templates": len({(row.task.domain, row.task.template) for row in rows}),
        "tokens_longest": max((row.tokens for row in rows), default=0),
        "dropped": dict(sorted(found.dropped.items())),
        "too_long": dict(sorted(found.too_long.items())),
        "support_by_template": support,
    }


def write(
    found: Cut,
    rows: Sequence[PromptRow],
    target: Path,
    *,
    version: str,
    parents: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    if target.exists() and any(target.iterdir()):
        raise MixError(f"{target} is not empty; a version is written once")
    if not rows:
        raise MixError("no prompt is eligible")
    target.mkdir(parents=True, exist_ok=True)
    files = write_shards(
        list(rows),
        target,
        "grpo_prompts",
        source=rows[0].source,
        license=rows[0].license,
        public=False,
    )
    document = {
        "version": version,
        "status": "sealed",
        "parents": dict(parents),
        "seed": seed,
        "sandbox_hash": sandbox_hash(),
        "summary": summarize(found, rows),
        "files": [entry.model_dump(mode="json") for entry in files],
    }
    write_manifest(target, document)
    return document


def read_prompts(root: Path) -> tuple[list[PromptRow], str]:
    rows: list[PromptRow] = []
    for entry in map(FileEntry.model_validate, read_manifest(root)["files"]):
        if file_sha256(root / entry.path) != entry.sha256:
            raise MixError(f"{entry.path} does not match its checksum")
        rows += read_shard(root, entry)
    return rows, ids_sha256([row.prompt_id for row in rows])


def read_trajectories(root: Path) -> Iterable[AttemptEnvelope]:
    for entry in map(FileEntry.model_validate, read_manifest(root)["files"]):
        if entry.kind == "traj":
            if file_sha256(root / entry.path) != entry.sha256:
                raise MixError(f"{entry.path} does not match its checksum")
            yield from read_shard(root, entry)


def show_prompt(messages: Sequence[Message]) -> str:
    """Compact JSON for a review table."""
    return json.dumps([essence(message) for message in messages], ensure_ascii=False)
