"""Preference pairs from several verified attempts at the same task.

Two branches share every message up to the first assistant turn in which they differ. Only what each
branch wrote after that point is scored. The sandbox decides which one is better, never a model.
"""

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property
from math import floor
from pathlib import Path
from typing import Any, Literal

from temper_engine.dataset import (
    FileEntry,
    file_sha256,
    ids_sha256,
    read_manifest,
    read_shard,
    write_manifest,
    write_shards,
)
from temper_engine.derived import DeclaredTool, PairRow
from temper_engine.importers.base import ImportedPreference
from temper_engine.overlap import EvaluationIndex
from temper_engine.provenance import prohibited
from temper_sandbox.core.episode import replay
from temper_sandbox.core.hashing import canonical_json, stable_hash
from temper_sandbox.core.records import (
    Message,
    PreferencePair,
    TranscriptError,
    validate_transcript,
)
from temper_sandbox.core.splits import require_trainable
from temper_sandbox.core.state import changes
from temper_sandbox.core.storage import AttemptEnvelope
from temper_sandbox.domains import load_domain

from .families import TextFamily
from .masking import Example, build, only_from
from .policy_samples import LICENSE, SampleStore
from .render import RenderError
from .rows import MixError

ORDER = "order.ids"
# Failures that say little about judgment. They are used only when nothing better is left.
EASY = ("malformed_reply", "forged_message", "step_cap")
Reason = Literal["success_vs_fail", "fewer_steps", "no_call"]


def essence(message: Message) -> list[Any]:
    """What a message says. Thinking is never part of a prompt or a target."""
    calls = [[call.id, call.name, call.arguments] for call in message.tool_calls]
    return [message.role, message.content or "", calls, message.tool_call_id]


@dataclass(frozen=True)
class Branch:
    """One attempt, replayed and reduced to what a comparison needs."""

    envelope: AttemptEnvelope
    changed: frozenset[str]  # state paths that differ from the start

    @classmethod
    def of(cls, envelope: AttemptEnvelope) -> "Branch":
        require_trainable(envelope.task)
        played = replay(envelope, load_domain(envelope.task.domain))
        if not played.matches:
            raise MixError(f"{envelope.task.task_id} does not replay: {played.differences[0]}")
        backend = played.backend
        return cls(envelope, frozenset(changes(backend.initial_state(), backend.world.state)))

    @property
    def traj_id(self) -> str:
        assert self.envelope.trajectory is not None
        return self.envelope.trajectory.traj_id

    @property
    def messages(self) -> list[Message]:
        assert self.envelope.trajectory is not None
        return self.envelope.trajectory.messages

    @property
    def verdict(self) -> Any:
        assert self.envelope.trajectory is not None
        return self.envelope.trajectory.verdict

    @property
    def malformed(self) -> bool:
        return self.envelope.termination == "malformed_reply"

    @property
    def called(self) -> bool:
        """Whether it tried to call anything, however badly."""
        return self.malformed or any(message.tool_calls for message in self.messages)

    @cached_property
    def content(self) -> str:
        return stable_hash([essence(message) for message in self.messages])

    @cached_property
    def start(self) -> str:
        """Attempts are comparable only from the same state, prompt and tools."""
        opening = [essence(message) for message in self.messages[:2]]
        task = self.envelope.task
        return stable_hash(
            [task.task_id, self.envelope.initial_snapshot_hash, opening, sorted(task.tool_names)]
        )

    @cached_property
    def mode(self) -> str:
        """How it failed. Two failures of the same kind teach mostly the same thing."""
        if self.envelope.termination in EASY:
            return str(self.envelope.termination)
        if self.envelope.task.call_policy != "must_call" and self.called:
            return "unneeded_call"
        failed = sorted(name for name, passed in self.verdict.checks.items() if not passed)
        return "+".join(failed)


# Rules. Each one is a predicate over two verified outcomes.


def success_over_failure(better: Branch, worse: Branch) -> bool:
    return better.verdict.success and not worse.verdict.success


def restraint_over_call(better: Branch, worse: Branch) -> bool:
    """The task needed no tool. One branch answered or asked, the other one called."""
    quiet = better.envelope.task.call_policy != "must_call"
    return quiet and success_over_failure(better, worse) and not better.called and worse.called


def same_result_in_fewer_steps(better: Branch, worse: Branch) -> bool:
    """Both succeed and touch the same things, so only the length differs."""
    return (
        better.verdict.success
        and worse.verdict.success
        and better.changed == worse.changed
        and better.verdict.steps < worse.verdict.steps
    )


RULES: tuple[tuple[Reason, Any], ...] = (
    ("no_call", restraint_over_call),
    ("success_vs_fail", success_over_failure),
    ("fewer_steps", same_result_in_fewer_steps),
)


def rule_for(better: Branch, worse: Branch) -> tuple[Reason, str] | None:
    return next(((r, p.__name__) for r, p in RULES if p(better, worse)), None)


def shared_prefix(left: Sequence[Message], right: Sequence[Message]) -> int:
    """Messages before the first difference, which must be an assistant turn in both branches."""
    limit = min(len(left), len(right))
    at = next((i for i in range(limit) if essence(left[i]) != essence(right[i])), limit)
    if at == limit:
        raise ValueError("one branch continues the other")
    if left[at].role != "assistant" or right[at].role != "assistant":
        raise ValueError("the branches differ in something the model did not write")
    validate_transcript(list(left[:at]))  # no call may be left without its result
    return at


@dataclass(frozen=True)
class Comparison:
    better: Branch
    worse: Branch
    reason: Reason
    rule: str
    split: int  # messages in the shared prefix

    @property
    def mode(self) -> str:
        return "extra_steps" if self.reason == "fewer_steps" else self.worse.mode

    @property
    def rank(self) -> tuple[Any, ...]:
        """Unneeded calls first, then near misses, then efficiency, then failures easy to avoid.

        Among near misses, the fewest failed checks and the latest split are the hardest to tell
        apart. The shortest success is the better example. IDs settle what remains.
        """
        easy = self.worse.mode in EASY
        level = 3 if easy else {"no_call": 0, "success_vs_fail": 1, "fewer_steps": 2}[self.reason]
        failed = sum(not passed for passed in self.worse.verdict.checks.values())
        ids = (self.better.traj_id, self.worse.traj_id)
        return (level, failed, -self.split, self.better.verdict.steps, *ids)

    @property
    def pair_id(self) -> str:
        task = self.better.envelope.task.task_id
        return stable_hash(["pair", task, self.better.traj_id, self.worse.traj_id, self.split])


def _refusal(comparison: Comparison) -> str | None:
    """Reasons that need no tokenizer. A cut-off reply has no end that could be scored."""
    worse = comparison.worse
    if worse.malformed and any("cut off" in error for error in worse.envelope.parse_errors):
        return "rejected_reply_was_cut_off"
    if worse.envelope.termination == "forged_message":
        return "rejected_reply_was_forged"
    return None


def compare_all(branches: Iterable[Branch], dropped: Counter[str]) -> list[Comparison]:
    """Every directed comparison inside each group of comparable attempts, best first."""
    groups: defaultdict[str, dict[str, Branch]] = defaultdict(dict)
    for branch in sorted(branches, key=lambda b: b.traj_id):
        if branch.content in groups[branch.start]:
            dropped["identical_attempt"] += 1
            continue
        groups[branch.start][branch.content] = branch
    if len(groups) > 1:
        dropped["different_start"] += len(groups) - 1
    found: list[Comparison] = []
    for group in groups.values():
        members = list(group.values())
        for index, left in enumerate(members):
            for right in members[index + 1 :]:
                forward, backward = rule_for(left, right), rule_for(right, left)
                if forward and backward:
                    dropped["contradictory"] += 1
                    continue
                if not forward and not backward:
                    both = left.verdict.success and right.verdict.success
                    dropped["equal_successes" if both else "both_failed"] += 1
                    continue
                better, worse = (left, right) if forward else (right, left)
                reason, rule = forward or backward  # type: ignore[misc]
                try:
                    split = shared_prefix(better.messages, worse.messages)
                except (ValueError, TranscriptError):
                    dropped["no_shared_decision"] += 1
                    continue
                comparison = Comparison(better, worse, reason, rule, split)
                if refusal := _refusal(comparison):
                    dropped[refusal] += 1
                    continue
                found.append(comparison)
    return sorted(found, key=lambda comparison: comparison.rank)


def pick(
    ranked: Sequence[Comparison],
    cap: int,
    accept: Callable[[Comparison], bool] = lambda comparison: True,
) -> tuple[list[Comparison], int]:
    """At most `cap` pairs, with different kinds of failure as long as there are any.

    A pair that is not accepted makes room for the next one. Also returns how many were not tried.
    """
    waiting, chosen = list(ranked), list[Comparison]()
    while waiting and len(chosen) < cap:
        modes = {comparison.mode for comparison in chosen}
        at = next((i for i, c in enumerate(waiting) if c.mode not in modes), 0)
        if accept(comparison := waiting.pop(at)):
            chosen.append(comparison)
    return chosen, len(waiting)


# Tokens


@dataclass(frozen=True)
class PairExample:
    """Token IDs of both branches. Labels cover only what each branch wrote on its own."""

    chosen: Example
    rejected: Example
    prompt: int  # tokens that both branches share before the first scored one

    @property
    def longest(self) -> int:
        return max(len(self.chosen.input_ids), len(self.rejected.input_ids))

    @property
    def counts(self) -> dict[str, int]:
        return {
            "prompt": self.prompt,
            "chosen_scored": self.chosen.supervised,
            "rejected_scored": self.rejected.supervised,
            "longest_branch": self.longest,
        }


def tokenize(
    family: TextFamily,
    prompt: Sequence[Message],
    chosen: Sequence[Message],
    rejected: Sequence[Message],
    tools: Sequence[Any],
    malformed: bool = False,
) -> PairExample:
    """Render both branches as whole conversations and keep only the labels after the split."""
    shared = sum(message.role == "assistant" for message in prompt)
    left = only_from(build(family, [*prompt, *chosen], tools), shared)
    right = only_from(build(family, [*prompt, *rejected], tools, raw_tail=malformed), shared)
    first = left.spans[0][0]
    if right.spans[0][0] != first or left.input_ids[:first] != right.input_ids[:first]:
        raise RenderError("branches_have_different_prompts")
    for example in (left, right):
        if not example.supervised:
            raise RenderError("nothing_supervised")
    return PairExample(left, right, first)


def tokenize_row(family: TextFamily, row: PairRow) -> PairExample:
    pair = row.pair
    return tokenize(family, pair.prompt, pair.chosen, pair.rejected, row.tools, row.malformed)


def declared(tools: Iterable[Any]) -> list[DeclaredTool]:
    return [
        DeclaredTool(name=t.name, description=t.description, parameters=t.parameters) for t in tools
    ]


@dataclass
class Built:
    rows: list[PairRow] = field(default_factory=list)
    dropped: Counter[str] = field(default_factory=Counter)
    useful_tasks: int = 0

    def add(self, row: PairRow, evaluation: EvaluationIndex, family: TextFamily, limit: int) -> str:
        """Keep the row, or say why not. No branch is ever cut to fit."""
        pair = row.pair
        try:
            tokens = tokenize_row(family, row).counts
        except RenderError as error:
            return self._drop(f"unrenderable:{error.reason}")
        if tokens["longest_branch"] > limit:
            return self._drop("too_long")
        if evaluation.hits([*pair.prompt, *pair.chosen, *pair.rejected]):
            return self._drop("overlaps_evaluation")
        self.rows.append(row.model_copy(update={"tokens": tokens}))
        return ""

    def _drop(self, reason: str) -> str:
        self.dropped[reason] += 1
        return reason


def from_samples(
    store: SampleStore,
    evaluation: EvaluationIndex,
    family: TextFamily,
    *,
    context: int,
    per_task: int = 2,
) -> Built:
    """Pairs of the tasks in which every slot is settled."""
    if generators := prohibited([store.schedule.parent]):
        raise MixError(f"samples of {generators} may not be used")
    built = Built()
    attempts = store.attempts()
    schedule = store.schedule
    lineage = {
        "parent": schedule.parent,
        "schedule": schedule.revision,
        "sandbox": schedule.sandbox,
        "parser": schedule.parser,
        "sampling": {
            "temperature": schedule.temperature,
            "top_p": schedule.top_p,
            "max_tokens": schedule.max_tokens,
        },
    }
    open_tasks = store.tasks.keys() - set(resolved := store.resolved_tasks())
    built.dropped["task_with_an_open_slot"] = len(open_tasks)
    by_task: defaultdict[str, list[AttemptEnvelope]] = defaultdict(list)
    for slot, envelope in attempts.items():
        by_task[slot.task_id].append(envelope)
    for task_id in resolved:
        ranked = compare_all(map(Branch.of, by_task[task_id]), built.dropped)
        kept, untried = pick(
            ranked,
            per_task,
            lambda c: not built.add(_row(c, lineage), evaluation, family, context),
        )
        built.dropped["over_the_cap"] += untried
        built.useful_tasks += bool(kept)
    return built


def _row(comparison: Comparison, lineage: Mapping[str, Any]) -> PairRow:
    better, worse, split = comparison.better, comparison.worse, comparison.split
    task = better.envelope.task
    names = set(task.tool_names)
    prompt = better.messages[:split]
    return PairRow(
        pair=PreferencePair(
            pair_id=comparison.pair_id,
            task_id=task.task_id,
            prompt=prompt,
            chosen=better.messages[split:],
            rejected=worse.messages[split:],
            reason=comparison.reason,
            source="policy",
        ),
        license=LICENSE,
        parent_ids=[better.traj_id, worse.traj_id],
        tools=declared(s for s in load_domain(task.domain).tools() if s.name in names),
        rule=comparison.rule,
        mode=comparison.mode,
        decision_index=sum(message.role == "assistant" for message in prompt),
        malformed=worse.malformed,
        lineage=dict(lineage),
        tokens={},
    )


def from_imports(
    records: Iterable[ImportedPreference],
    evaluation: EvaluationIndex,
    family: TextFamily,
    *,
    context: int,
    count: int,
    seed: int,
) -> Built:
    """Imported preferences in a seeded order. Their direction is the source's own, not ours."""
    built = Built()
    ordered = sorted(records, key=lambda r: stable_hash([seed, "import_pairs", r.example_id]))
    for record in ordered:
        if len(built.rows) == count:
            built.dropped["over_the_cap"] += 1
            continue
        if prohibited(record.lineage.generators):
            built.dropped["prohibited_generator"] += 1
            continue
        restraint = record.rejected_behavior == "call" and record.chosen_behavior != "call"
        pair = PreferencePair(
            pair_id=stable_hash(["pair", record.example_id]),
            task_id=record.example_id,
            prompt=record.prompt,
            chosen=record.chosen,
            rejected=record.rejected,
            # "operator" stands for a preference from outside that no rule of ours has checked.
            reason="no_call" if restraint else "operator",
            source=record.source,
        )
        row = PairRow(
            pair=pair,
            license=record.license,
            parent_ids=[record.example_id],
            tools=declared(record.tools),
            rule="preferred_by_the_source",
            mode=f"{record.chosen_behavior}_over_{record.rejected_behavior}",
            decision_index=0,
            lineage=record.lineage.model_dump(mode="json"),
            tokens={},
        )
        built.add(row, evaluation, family, context)
    return built


def import_quota(policy_pairs: int, maximum: int, share: float) -> int:
    """Imports stay a minority, also when the policy yields fewer pairs than hoped."""
    exact = Fraction(share).limit_denominator(1000)  # 1/3 as a float would lose a row
    return min(maximum, floor(policy_pairs * exact / (1 - exact)))


def read_import_pairs(root: Path) -> list[ImportedPreference]:
    found = []
    for entry in map(FileEntry.model_validate, read_manifest(root)["files"]):
        if entry.kind == "import_pairs":
            if file_sha256(root / entry.path) != entry.sha256:
                raise MixError(f"{entry.path} does not match its checksum")
            found += read_shard(root, entry)
    return found


# Files


def order_of(rows: Iterable[PairRow], seed: int) -> list[str]:
    ids = [row.pair.pair_id for row in rows]
    return sorted(ids, key=lambda name: stable_hash([seed, "order", name]))


def summarize(
    policy: Built, imported: Built, order: Sequence[str], sampled: Mapping[str, Any], target: int
) -> dict[str, Any]:
    rows = [*policy.rows, *imported.rows]

    def spread(key: str) -> dict[str, int]:
        values = sorted(row.tokens[key] for row in rows)
        return {"median": values[len(values) // 2], "largest": values[-1]} if values else {}

    tasks = sampled["fully_sampled_tasks"]
    return {
        "pairs": len(rows),
        "target": target,
        "shortfall": max(0, target - len(rows)),
        "order_sha256": ids_sha256(order),
        "sources": dict(sorted(Counter(row.pair.source for row in rows).items())),
        "licenses": dict(sorted(Counter(row.license for row in rows).items())),
        "reasons": {
            source: dict(sorted(Counter(r.pair.reason for r in built.rows).items()))
            for source, built in (("policy", policy), ("when2call", imported))
        },
        "failure_modes": dict(sorted(Counter(row.mode for row in policy.rows).items())),
        "dropped": {
            "policy": dict(sorted((k, v) for k, v in policy.dropped.items() if v)),
            "when2call": dict(sorted((k, v) for k, v in imported.dropped.items() if v)),
        },
        "useful_tasks": policy.useful_tasks,
        "pairs_per_100_tasks": round(100 * len(policy.rows) / tasks, 1) if tasks else None,
        "tokens": {name: spread(name) for name in ("prompt", "chosen_scored", "rejected_scored")}
        | {"longest_branch": spread("longest_branch")},
        "samples": dict(sampled),
    }


def write(
    policy: Built,
    imported: Built,
    target: Path,
    *,
    version: str,
    seed: int,
    parents: Mapping[str, Any],
    sampled: Mapping[str, Any],
    wanted: int,
) -> dict[str, Any]:
    """A private derivative version. An existing one is never replaced."""
    if target.exists() and any(target.iterdir()):
        raise MixError(f"{target} is not empty; a version is written once")
    if not policy.rows:
        raise MixError("the samples gave no pair")
    target.mkdir(parents=True, exist_ok=True)
    files = write_shards(
        policy.rows,
        target,
        "pairs",
        source="policy",
        license=LICENSE,
        folder="policy",
        public=False,
    )
    if imported.rows:
        files += write_shards(
            imported.rows,
            target,
            "pairs",
            source="when2call",
            license=imported.rows[0].license,
            folder="when2call",
            public=False,
            structural=True,
        )
    order = order_of([*policy.rows, *imported.rows], seed)
    (target / ORDER).write_text("".join(f"{name}\n" for name in order), "utf-8")
    document = {
        "version": version,
        "status": "sealed",
        "parents": dict(parents),
        "seed": seed,
        "summary": summarize(policy, imported, order, sampled, wanted),
        "order": {"path": ORDER, "sha256": file_sha256(target / ORDER)},
        "files": [entry.model_dump(mode="json") for entry in files],
    }
    write_manifest(target, document)
    return document


def read_pairs(root: Path) -> tuple[list[PairRow], str]:
    """The rows in training order, checked against the manifest, and the digest of that order."""
    manifest = read_manifest(root)
    if file_sha256(root / ORDER) != manifest["order"]["sha256"]:
        raise MixError(f"{root / ORDER} differs from its manifest")
    order = (root / ORDER).read_text("utf-8").splitlines()
    rows: dict[str, PairRow] = {}
    for entry in map(FileEntry.model_validate, manifest["files"]):
        if file_sha256(root / entry.path) != entry.sha256:
            raise MixError(f"{entry.path} does not match its checksum")
        rows |= {row.pair.pair_id: row for row in read_shard(root, entry)}
    if set(order) != rows.keys() or len(set(order)) != len(order):
        raise MixError(f"{root / ORDER} does not list exactly the stored pairs")
    return [rows[name] for name in order], ids_sha256(order)


def public_report(document: Mapping[str, Any], rows: Sequence[PairRow]) -> dict[str, Any]:
    """Counts and IDs for docs/results. No text of any conversation."""
    policy = [row for row in rows if row.pair.source == "policy"]
    return {
        "version": document["version"],
        "parents": document["parents"],
        **document["summary"],
        "unique_tasks": sorted({row.pair.task_id for row in policy}),
        "attempts_used": sorted({name for row in policy for name in row.parent_ids}),
        "rules": json.loads(canonical_json(sorted({row.rule for row in rows}))),
    }
