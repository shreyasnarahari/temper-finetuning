"""Choose the ordered rows of a training mixture from one frozen dataset version.

The dataset is never changed. A mixture is a list of row IDs with the reason each one was taken,
plus nested subsets for single experiments. Rows that satisfy a scarce requirement are chosen first,
and the remaining places are filled in an order that depends only on the seed.
"""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache, partial
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator
from temper_engine.dataset import (
    MANIFEST,
    FileEntry,
    file_problems,
    file_sha256,
    ids_sha256,
    read_manifest,
    read_shard,
    row_id,
    write_manifest,
)
from temper_engine.overlap import EvaluationIndex
from temper_engine.parallel import in_chunks, workers
from temper_engine.quotas import observed
from temper_engine.release import TASKS
from temper_engine.similarity import DuplicateIndex, calls_hash
from temper_sandbox.core.episode import replay
from temper_sandbox.core.hashing import canonical_json, stable_hash
from temper_sandbox.core.records import Message
from temper_sandbox.core.splits import require_trainable
from temper_sandbox.core.storage import AttemptEnvelope
from temper_sandbox.domains import load_domain

from .families import FamilySpec, TextFamily, load_specs, open_family
from .masking import build
from .render import RenderError
from .rows import ROWS, MixError, conversation

SourceName = Literal["temper", "toucan", "when2call", "xlam"]
SOURCES: tuple[SourceName, ...] = ("temper", "toucan", "when2call", "xlam")
Tag = Literal["no_call", "clarify", "parallel", "three_calls", "error_recovery"]
NEVER_CALLS = frozenset({"no_call", "refuse", "clarify"})


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Parent(_Section):
    version: str
    path: Path
    manifest_sha256: str | None = None
    allow_candidate: bool = False  # only for rehearsals


class Subset(_Section):
    """A nested list for a model with a shorter context, weighted toward hard rows."""

    rows: PositiveInt
    lengths: dict[str, PositiveInt]
    minimum: dict[Tag, int]
    template_cap: PositiveInt


class MixConfig(_Section):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]*$")
    replaces: str | None = None  # the original definition that this candidate departs from
    reason: str | None = None
    parent: Parent
    families: Path
    evaluation: Path
    seed: int
    sources: dict[SourceName, int]
    minimum: dict[Tag, int]
    template_cap: PositiveInt
    lengths: dict[str, PositiveInt]
    hard_subset: Subset
    prefix: PositiveInt

    @model_validator(mode="after")
    def _is_consistent(self) -> "MixConfig":
        if self.hard_subset.rows > self.rows or self.prefix > self.rows:
            raise ValueError("a subset is larger than the mixture")
        if (self.replaces is None) != (self.reason is None):
            raise ValueError("a candidate mixture names what it replaces and why")
        return self

    @property
    def rows(self) -> int:
        return sum(self.sources.values())

    @property
    def measured(self) -> tuple[str, ...]:
        return tuple(sorted({*self.lengths, *self.hard_subset.lengths}))


def load_config(path: Path) -> MixConfig:
    return MixConfig.model_validate(yaml.safe_load(path.read_text("utf-8")))


# One row, reduced to what selection needs


@dataclass(frozen=True)
class Candidate:
    row_id: str
    source: SourceName
    license: str
    shard: str
    order: str  # sorts rows at random, the same way every time
    domain: str | None = None
    template: str | None = None  # qualified by its domain
    policy: str | None = None
    tags: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()  # behaviors that the source does not let us judge
    calls: int = 0
    user_turns: int = 1
    lengths: Mapping[str, int] = field(default_factory=dict)
    supervised: Mapping[str, int] = field(default_factory=dict)
    pass_rate: float | None = None  # of the teacher on this template

    def fits(self, limits: Mapping[str, int]) -> bool:
        return all(self.lengths[name] <= limit for name, limit in limits.items())


def _distinct_calls(messages: Iterable[Message]) -> int:
    return len({canonical_json([c.name, c.arguments]) for m in messages for c in m.tool_calls})


def _facts(record: Any) -> dict[str, Any]:
    messages, _ = conversation(record)
    facts: dict[str, Any] = {
        "calls": _distinct_calls(messages),
        "user_turns": sum(message.role == "user" for message in messages),
        "license": record.trajectory.license if hasattr(record, "trajectory") else record.license,
    }
    if isinstance(record, AttemptEnvelope):
        require_trainable(record.task)
        played = replay(record, load_domain(record.task.domain))
        assert record.trajectory is not None
        if not played.matches or not record.trajectory.verdict.success:
            raise MixError(f"{row_id(record)} is not a verified success")
        return facts | {
            "source": "temper",
            "domain": record.task.domain,
            "template": f"{record.task.domain}/{record.task.template}",
            "policy": record.task.call_policy,
            "tags": observed(record.task, played.backend.events),
        }
    # Structure shows whether calls were parallel. It does not show whether an error was repaired.
    names = {"direct": "no_call", "clarify": "clarify", "refuse": "refuse"}
    tags = [names[record.behavior]] if record.behavior in names else []
    if any(len(message.tool_calls) > 1 for message in messages):
        tags.append("parallel")
    if facts["calls"] >= 3:
        tags.append("three_calls")
    unknown = ("error_recovery",) if record.behavior == "call" else ()
    return facts | {"source": record.source, "tags": tuple(tags), "unknown": unknown}


@cache
def _family(spec_json: str, directory: str | None) -> TextFamily:
    spec = FamilySpec.model_validate_json(spec_json)
    return open_family(spec, Path(directory) if directory else None)


def _measure(
    families: list[tuple[str, str, str | None]], seed: int, batch: list[tuple[str, Any]]
) -> list[tuple[dict[str, Any], str | None]]:
    """Facts and token counts, or the reason why a model cannot be trained on the row."""
    found = []
    for shard, record in batch:
        identifier = row_id(record)
        facts = _facts(record) | {
            "row_id": identifier,
            "shard": shard,
            "order": stable_hash([seed, "mix", identifier]),
        }
        messages, tools = conversation(record)
        lengths, supervised, refusal = {}, {}, None
        if facts["source"] == "toucan" and facts["user_turns"] < 2:
            refusal = "not_multi_turn"  # the plan takes only multi-turn rows from this source
        for name, spec, directory in families if refusal is None else ():
            try:
                example = build(_family(spec, directory), messages, tools)
            except RenderError as error:
                refusal = f"unrenderable:{error.reason}"
                break
            lengths[name], supervised[name] = len(example.input_ids), example.supervised
        found.append((facts | {"lengths": lengths, "supervised": supervised}, refusal))
    return found


# Selection


class Shortage(MixError):
    def __init__(
        self,
        constraint: str,
        needed: int,
        found: int,
        reserve: Mapping[str, int],
        gaps: Sequence[str] = (),
    ) -> None:
        self.constraint, self.needed, self.found = constraint, needed, found
        self.reserve, self.gaps = dict(reserve), list(gaps)
        detail = "; ".join(gaps) or f"{needed} rows needed, {found} placed"
        super().__init__(f"{constraint}: {detail}. Eligible rows not taken: {self.reserve}")


@dataclass
class Rules:
    minimum: Mapping[str, int]
    template_cap: int
    sources: Mapping[str, int] | None  # None takes rows from any source
    rows: int


Rank = Callable[[Candidate], Any]


class _Selection:
    def __init__(self, rules: Rules) -> None:
        self.rules = rules
        self.reasons: dict[str, str] = {}
        self.taken: list[Candidate] = []
        self.sources: Counter[str] = Counter()
        self.templates: Counter[str] = Counter()
        self.tags: Counter[str] = Counter()

    def has_room(self, row: Candidate) -> bool:
        quota = self.rules.sources
        return (
            row.row_id not in self.reasons
            and len(self.taken) < self.rules.rows
            and (quota is None or self.sources[row.source] < quota.get(row.source, 0))
            and (row.template is None or self.templates[row.template] < self.rules.template_cap)
        )

    def deficits(self) -> dict[str, int]:
        gaps = {tag: low - self.tags[tag] for tag, low in self.rules.minimum.items()}
        return {tag: gap for tag, gap in gaps.items() if gap > 0}

    def take(self, row: Candidate, reason: str) -> None:
        self.reasons[row.row_id] = reason
        self.taken.append(row)
        self.sources[row.source] += 1
        self.tags.update(row.tags)
        if row.template is not None:
            self.templates[row.template] += 1

    def reserve(self, pool: Iterable[Candidate]) -> Counter[str]:
        return Counter(row.source for row in pool if row.row_id not in self.reasons)


def _balanced(selection: _Selection, rows: list[Candidate], places: int) -> None:
    """Always take the next row from the domain and behavior that has the fewest so far."""
    buckets: dict[tuple[str, str], list[Candidate]] = {}
    for row in rows:
        key = (row.domain or "", row.tags[0] if row.tags else "plain")
        buckets.setdefault(key, []).append(row)
    filled = Counter(
        (row.domain or "", row.tags[0] if row.tags else "plain") for row in selection.taken
    )
    queues = {key: iter(found) for key, found in sorted(buckets.items())}
    while places > 0 and queues:
        key = min(queues, key=lambda name: (filled[name], name))
        row = next((row for row in queues[key] if selection.has_room(row)), None)
        if row is None:
            del queues[key]
            continue
        selection.take(row, "balance")
        filled[key] += 1
        places -= 1


def _last_resort(row: Candidate) -> bool:
    """When2Call gives answers and questions first. Its refusals only fill what is left."""
    return "refuse" in row.tags


def _source_rank(row: Candidate) -> tuple[bool, str]:
    return (_last_resort(row), row.order)


def missing_supply(pool: Sequence[Candidate], rules: Rules) -> list[str]:
    """Behaviors and sources that no choice of rows could satisfy, all at once."""
    tags = Counter(tag for row in pool for tag in row.tags)
    sources = Counter(row.source for row in pool)
    wanted = [(f"{tag} rows", tags[tag], low) for tag, low in rules.minimum.items()]
    wanted += [(f"rows from {s}", sources[s], low) for s, low in (rules.sources or {}).items()]
    return [f"{low} {name} needed, {have} eligible" for name, have, low in wanted if have < low]


def choose(pool: Sequence[Candidate], rules: Rules, rank: Rank | None = None) -> _Selection:
    """Scarce behaviors first, then every source's remaining places."""
    if gaps := missing_supply(pool, rules):
        raise Shortage("supply", rules.rows, len(pool), Counter(r.source for r in pool), gaps)
    selection = _Selection(rules)
    rank = rank or _source_rank
    supply = Counter(tag for row in pool for tag in row.tags)
    for tag in sorted(rules.minimum, key=lambda t: (supply[t] - rules.minimum[t], t)):
        holders = [row for row in pool if tag in row.tags]
        while tag in (gaps := selection.deficits()):
            open_rows = [row for row in holders if selection.has_room(row)]
            if not open_rows:
                raise Shortage(
                    tag, rules.minimum[tag], selection.tags[tag], selection.reserve(holders)
                )
            # Rows that close several gaps at once leave more places for everything else.
            open_rows.sort(key=lambda row: (-len(gaps.keys() & set(row.tags)), rank(row)))
            for row in open_rows:
                if tag not in selection.deficits():
                    break
                if selection.has_room(row):
                    selection.take(row, f"minimum:{tag}")
    ordered = sorted(pool, key=rank)
    if rules.sources is None:
        for row in ordered:
            if selection.has_room(row):
                selection.take(row, "rank")
    else:
        for source, quota in rules.sources.items():
            rows = [row for row in ordered if row.source == source]
            for last in (False, True):
                level = [row for row in rows if _last_resort(row) is last]
                _balanced(selection, level, quota - selection.sources[source])
            if selection.sources[source] < quota:
                raise Shortage(
                    f"source {source}", quota, selection.sources[source], selection.reserve(rows)
                )
    if len(selection.taken) < rules.rows:
        raise Shortage("rows", rules.rows, len(selection.taken), selection.reserve(pool))
    return selection


def hardness(row: Candidate) -> tuple[int, int, int, str]:
    """Low teacher pass rate first, then many calls, then direct answers. Unknown is not hard."""
    rate = 1.0 if row.pass_rate is None else row.pass_rate
    return (int(rate * 10), -row.calls, 0 if "no_call" in row.tags else 1, row.order)


def without_no_call(prefix: Sequence[Candidate], pool: Sequence[Candidate]) -> dict[str, str]:
    """A calling row of similar source, difficulty and length for every direct answer."""
    used = {row.row_id for row in prefix}
    free = [row for row in pool if row.row_id not in used and not NEVER_CALLS & set(row.tags)]
    pairs: dict[str, str] = {}
    for row in prefix:
        if not {"no_call", "refuse"} & set(row.tags):
            continue
        if not free:
            raise Shortage("replacements for no_call", 1, 0, {})
        size = max(row.lengths.values())
        best = min(
            free,
            key=lambda other: (
                other.source != row.source,
                abs(hardness(other)[0] - hardness(row)[0]),
                abs(max(other.lengths.values()) - size),
                other.order,
            ),
        )
        free.remove(best)
        pairs[row.row_id] = best.row_id
    return pairs


# Building


@dataclass(frozen=True)
class Mixture:
    config: MixConfig
    parent_sha256: str
    digests: dict[str, dict[str, str]]
    rows: list[Candidate]
    reasons: dict[str, str]
    hard: list[str]
    hard_reasons: dict[str, str]
    replacements: dict[str, str]
    excluded: dict[str, str]
    pool: dict[str, Candidate]
    rebuilt: bool

    @property
    def prefix(self) -> list[str]:
        return [row.row_id for row in self.rows[: self.config.prefix]]

    @property
    def ablation(self) -> list[str]:
        return [self.replacements.get(name, name) for name in self.prefix]


def _pass_rates(records: Iterable[tuple[FileEntry, list[Any]]]) -> dict[str, float]:
    """Share of the published attempts per template that were verified successes."""
    good: Counter[str] = Counter()
    every: Counter[str] = Counter()
    for entry, rows in records:
        for row in rows:
            name = f"{row.task.domain}/{row.task.template}"
            every[name] += 1
            good[name] += entry.kind == "traj"
    return {name: good[name] / total for name, total in every.items()}


def _exclude(row: Candidate, config: MixConfig) -> str | None:
    for name, limit in config.lengths.items():
        if row.lengths[name] > limit:
            return f"too_long:{name}"
    return None


def load_pool(
    config: MixConfig,
    root: Path,
    evaluation: EvaluationIndex,
    directories: Mapping[str, Path] | None = None,
    processes: int = 6,
) -> tuple[list[Candidate], dict[str, str], str, dict[str, dict[str, str]]]:
    """Every eligible row of the parent, and why the others are not."""
    parent = root / config.parent.path
    if not (parent / MANIFEST).exists():
        raise MixError(f"{parent} has no dataset; {config.parent.version} must be frozen first")
    digest = file_sha256(parent / MANIFEST)
    if config.parent.manifest_sha256 not in (None, digest):
        raise MixError(f"{parent} has manifest {digest}, not {config.parent.manifest_sha256}")
    manifest = read_manifest(parent)
    if manifest["version"] != config.parent.version:
        raise MixError(f"{parent} holds {manifest['version']}, not {config.parent.version}")
    if manifest.get("status") != "sealed" and not config.parent.allow_candidate:
        raise MixError(f"{config.parent.version} is a {manifest.get('status')}, not sealed")
    if config.parent.manifest_sha256 is None and not config.parent.allow_candidate:
        raise MixError(f"pin parent.manifest_sha256 to {digest} before building the real mixture")
    if damaged := file_problems(parent, manifest, ignore=[TASKS]):
        raise MixError("the parent dataset is damaged: " + "; ".join(damaged[:5]))

    specs = load_specs(root / config.families)
    places = directories or {}
    families = [
        (name, specs[name].model_dump_json(), str(places[name]) if name in places else None)
        for name in config.measured
    ]
    digests = {name: _family(spec, place).digests for name, spec, place in families}

    shards = [
        (entry, read_shard(parent, entry))
        for entry in map(FileEntry.model_validate, manifest["files"])
        if entry.kind in ("traj", "failures", "imports")
    ]
    rates = _pass_rates((e, rows) for e, rows in shards if e.kind in ("traj", "failures"))
    items = [(e.path, row) for e, rows in shards if e.kind != "failures" for row in rows]
    check = partial(_measure, families, config.seed)
    with workers(processes) as run:
        measured = [item for part in run(check, in_chunks(items, 50)) for item in part]

    excluded: dict[str, str] = {}
    candidates: list[tuple[Candidate, Any]] = []
    for (facts, refusal), (_, record) in zip(measured, items, strict=True):
        if refusal is not None:
            excluded[facts["row_id"]] = refusal
            continue
        row = Candidate(**facts, pass_rate=rates.get(facts.get("template") or ""))
        reason = _exclude(row, config)
        if reason is None and evaluation.hits(conversation(record)[0]):
            reason = "overlaps_evaluation"
        if reason is not None:
            excluded[row.row_id] = reason
            continue
        candidates.append((row, record))

    # Verified rows are indexed first, so an imported copy is the one that goes.
    candidates.sort(key=lambda item: (SOURCES.index(item[0].source), item[0].order))
    index, pool = DuplicateIndex(config.seed), []
    for row, record in candidates:
        messages, _ = conversation(record)
        text = "\n".join(m.content or "" for m in messages if m.role == "user")
        calls = calls_hash(messages)
        if match := index.find(text, calls):
            excluded[row.row_id] = f"duplicate_of:{match.winner}"
            continue
        index.add(row.row_id, text, calls)
        pool.append(row)
    return pool, excluded, digest, digests


def build_mixture(
    config: MixConfig,
    pool: Sequence[Candidate],
    excluded: Mapping[str, str],
    parent_sha256: str,
    digests: Mapping[str, dict[str, str]],
) -> Mixture:
    rules = Rules(config.minimum, config.template_cap, config.sources, config.rows)
    hard = config.hard_subset
    hard_rules = Rules(hard.minimum, hard.template_cap, None, hard.rows)
    selection, rebuilt = choose(pool, rules), False
    try:
        chosen = choose([r for r in selection.taken if r.fits(hard.lengths)], hard_rules, hardness)
    except Shortage:
        # Too many rows are longer than the shorter context. Choose the parent again without them.
        rebuilt = True
        selection = choose([row for row in pool if row.fits(hard.lengths)], rules)
        chosen = choose(selection.taken, hard_rules, hardness)
    ordered = sorted(
        selection.taken, key=lambda row: stable_hash([config.seed, "order", row.row_id])
    )
    members = {row.row_id for row in chosen.taken}
    return Mixture(
        config=config,
        parent_sha256=parent_sha256,
        digests=dict(digests),
        rows=ordered,
        reasons=selection.reasons,
        hard=[row.row_id for row in ordered if row.row_id in members],
        hard_reasons=chosen.reasons,
        replacements=without_no_call(ordered[: config.prefix], pool),
        excluded=dict(excluded),
        pool={row.row_id: row for row in pool},
        rebuilt=rebuilt,
    )


def describe(rows: Sequence[Candidate]) -> dict[str, Any]:
    """Counts for a report. `unknown` lists behaviors that nobody can claim for those rows."""

    def count(values: Iterable[str]) -> dict[str, int]:
        return dict(sorted(Counter(values).items()))

    templates = Counter(row.template for row in rows if row.template)
    temper = sum(templates.values())
    fullest = max(templates.values(), default=0)
    return {
        "rows": len(rows),
        "sources": count(row.source for row in rows),
        "licenses": count(row.license for row in rows),
        "tags": count(tag for row in rows for tag in row.tags),
        "tags_by_source": {
            source: count(tag for row in rows if row.source == source for tag in row.tags)
            for source in sorted({row.source for row in rows})
        },
        "unknown_by_source": count(f"{r.source}:{tag}" for r in rows for tag in r.unknown),
        "domains": count(row.domain for row in rows if row.domain),
        "templates": len(templates),
        "fullest_template": fullest,
        "fullest_template_share_of_temper": round(fullest / temper, 4) if temper else None,
        "tokens": {
            name: {
                "total": sum(row.lengths[name] for row in rows),
                "supervised": sum(row.supervised[name] for row in rows),
                "longest": max(row.lengths[name] for row in rows),
            }
            for name in (sorted(rows[0].lengths) if rows else ())
        },
    }


def summary(mix: Mixture) -> dict[str, Any]:
    lists = {"all": [row.row_id for row in mix.rows], "hard": mix.hard}
    lists |= {"prefix": mix.prefix, "no-call-ablation": mix.ablation}
    return {
        "name": mix.config.name,
        "replaces": mix.config.replaces,
        "reason": mix.config.reason,
        "config_sha256": stable_hash(mix.config.model_dump(mode="json")),
        "parent": {"version": mix.config.parent.version, "manifest_sha256": mix.parent_sha256},
        "selection_seed": mix.config.seed,
        "tokenizers": mix.digests,
        "rebuilt_for_shorter_context": mix.rebuilt,
        "excluded": dict(
            sorted(Counter(reason.split(":")[0] for reason in mix.excluded.values()).items())
        ),
        "reasons": dict(sorted(Counter(mix.reasons.values()).items())),
        "replaced_no_call_rows": len(mix.replacements),
        "subsets": {
            name: {"ids_sha256": ids_sha256(ids), **describe([mix.pool[i] for i in ids])}
            for name, ids in lists.items()
        },
    }


def write(mix: Mixture, target: Path) -> dict[str, Any]:
    """Write a new directory. An existing mixture is never replaced."""
    if target.exists() and any(target.iterdir()):
        raise MixError(f"{target} is not empty; a mixture is written once")
    target.mkdir(parents=True, exist_ok=True)

    def lines(path: str, rows: Iterable[dict[str, Any]]) -> None:
        text = "".join(canonical_json(row) + "\n" for row in rows)
        (target / path).write_text(text, "utf-8")

    vocabulary = {name: digest["vocabulary"] for name, digest in mix.digests.items()}
    # A replacement may also be one of the later rows of the mixture. Each row gets one line.
    used = {row.row_id: row for row in mix.rows}
    used |= {name: mix.pool[name] for name in sorted(mix.replacements.values())}
    lines(
        ROWS,
        (
            {
                "row_id": row.row_id,
                "parent_revision": mix.parent_sha256,
                "shard": row.shard,
                "source": row.source,
                "license": row.license,
                "domain": row.domain,
                "template": row.template,
                "policy": row.policy,
                "observed_tags": list(row.tags),
                "unknown_tags": list(row.unknown),
                "selection_seed": mix.config.seed,
                "reason": mix.reasons.get(row.row_id, "ablation"),
                "tokens": {vocabulary[name]: count for name, count in row.lengths.items()},
            }
            for row in used.values()
        ),
    )
    lines("excluded.jsonl", ({"row_id": k, "reason": v} for k, v in sorted(mix.excluded.items())))
    lines(
        "replacements.jsonl",
        ({"removed": old, "added": new} for old, new in mix.replacements.items()),
    )
    document = summary(mix)
    for name, ids in (
        ("all", [row.row_id for row in mix.rows]),
        ("hard", mix.hard),
        ("prefix", mix.prefix),
        ("no-call-ablation", mix.ablation),
    ):
        (target / f"{name}.ids").write_text("".join(i + "\n" for i in ids), "utf-8")
        document["subsets"][name]["path"] = f"{name}.ids"
    document["files"] = {
        path.name: file_sha256(path) for path in sorted(target.iterdir()) if path.is_file()
    }
    write_manifest(target, document)
    return document
