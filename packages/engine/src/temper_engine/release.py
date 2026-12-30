"""Freeze a campaign as a dataset version that another session can check without this machine.

A version starts as a `candidate`. It becomes `sealed` when a person has judged a fixed random
sample of the final population and enough rows were correct. Sealed files never change. A repair is
a new version.
"""

import shutil
import tempfile
from collections import Counter
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

from temper_sandbox.core.episode import replay
from temper_sandbox.core.hashing import stable_hash
from temper_sandbox.core.identity import sandbox_hash
from temper_sandbox.core.records import Task, TranscriptError
from temper_sandbox.core.rng import make_rng
from temper_sandbox.core.splits import SplitError, require_trainable
from temper_sandbox.core.storage import AttemptEnvelope, read_jsonl, write_jsonl
from temper_sandbox.domains import load_domain

from .config import Quotas
from .dataset import (
    MANIFEST,
    FileEntry,
    file_problems,
    file_sha256,
    read_manifest,
    row_id,
    write_manifest,
    write_shards,
)
from .engine import Engine
from .importers.pools import example_problems
from .nodes.verify import judge
from .overlap import EvaluationIndex
from .parallel import in_chunks, workers
from .provenance import prohibited
from .quotas import Population, Row, observed
from .remote import BranchStore
from .store import Audit, Ledger

TASKS = "tasks/train.jsonl"
FINAL_SAMPLE, FINAL_CORRECT = 200, 180


class ReleaseError(RuntimeError):
    """The dataset is not fit to be frozen."""


def publication_audit(ledger: Ledger, seed: int, size: int = FINAL_SAMPLE) -> Audit:
    """A fixed random sample of the final rows, drawn apart from the block audits."""
    rows = [row.traj_id for _, row in ledger.accepted()]
    rng = make_rng(seed, "publication", ledger.population_sha256())
    return ledger.open_publication(tuple(rng.sample(rows, min(size, len(rows)))))


def audit_result(ledger: Ledger) -> dict[str, Any]:
    """Every round, plus the one that judged the population as it is now."""
    current = ledger.population_sha256()
    rounds, latest = [], None
    for item in ledger.publication_history():
        decision = item["decision"]
        if decision is None:
            continue
        verdicts = Counter(row["decision"] for row in decision["rows"])
        defects = Counter(d for row in decision["rows"] for d in row["defects"])
        summary = {
            "round": item["round"],
            "reviewed": len(decision["rows"]),
            "correct": verdicts["accept"],
            "defects": dict(sorted(defects.items())),
            "decision_sha256": stable_hash(decision),
            "population_sha256": item["population_sha256"],
        }
        rounds.append(summary)
        if item["population_sha256"] == current:
            latest = summary
    return {"required_correct_share": FINAL_CORRECT / FINAL_SAMPLE, "rounds": rounds} | (
        {"current": latest} if latest else {}
    )


def enough_correct(audit: dict[str, Any], rows: int) -> bool:
    current = audit.get("current")
    if current is None or current["reviewed"] < min(FINAL_SAMPLE, rows):
        return False
    return current["correct"] * FINAL_SAMPLE >= FINAL_CORRECT * current["reviewed"]


def _coverage(rows: Sequence[AttemptEnvelope], behaviors: Counter[str]) -> dict[str, Any]:
    templates = Counter(f"{r.task.domain}/{r.task.template}" for r in rows)
    return {
        "rows": len(rows),
        "distinct_tasks": len({r.task.task_id for r in rows}),
        "behaviors": dict(sorted(behaviors.items())),
        "domains": dict(sorted(Counter(r.task.domain for r in rows).items())),
        "policies": dict(sorted(Counter(r.task.call_policy for r in rows).items())),
        "templates": len(templates),
        "fullest_template": max(templates.values(), default=0),
    }


def build_release(
    engine: Engine, target: Path, *, commit: str, imports: Path | None = None
) -> dict[str, Any]:
    """Write every shard and the manifest. The directory appears only when it is complete.

    A candidate is written again, because rows and reviews may have been added. Anything else that
    is already there stays: a sealed version, another version, or files that no build wrote.
    """
    existing = target.exists() and any(target.iterdir())
    if existing and (problem := _keep_reason(target, engine.config.version)):
        raise ReleaseError(f"{target} is not empty and {problem}; it is not replaced")
    building = target.with_name(f".{target.name}.building")
    shutil.rmtree(building, ignore_errors=True)  # what a failed build left
    manifest = _write_release(engine, building, commit, imports)
    if existing:
        shutil.rmtree(target)
    elif target.exists():
        target.rmdir()
    building.rename(target)
    return manifest


def _status(target: Path) -> str | None:
    """The status of a version, or None for a directory without a manifest of ours."""
    return read_manifest(target).get("status") if (target / MANIFEST).exists() else None


def _keep_reason(target: Path, version: str) -> str | None:
    if _status(target) != "candidate":
        return "holds no candidate"
    manifest = read_manifest(target)
    if manifest["version"] != version:
        return f"holds a candidate of {manifest['version']}"
    written = {entry["path"] for entry in manifest["files"]} | {TASKS, MANIFEST}
    present = {p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()}
    if foreign := sorted(present - written):
        return f"holds {foreign[0]}, which no build wrote"
    return None


def is_sealed(target: Path) -> bool:
    return _status(target) == "sealed"


def _write_release(
    engine: Engine, target: Path, commit: str, imports: Path | None
) -> dict[str, Any]:
    ledger, config = engine.ledger, engine.config
    ledger.check()
    accepted = [ledger.envelope(row.traj_id) for _, row in ledger.accepted()]
    if not accepted:
        raise ReleaseError("the campaign has no accepted rows")
    dispositions = ledger.dispositions()
    failed = [
        envelope
        for key, (name, *_) in dispositions.items()
        if name == "verifier_failed" and (envelope := ledger.attempt(key))
    ]
    target.mkdir(parents=True, exist_ok=True)
    files = write_shards(accepted, target, "traj", source="teacher", license=config.license)
    if failed:
        files += write_shards(
            failed, target, "failures", source="teacher", license=config.license, public=False
        )
    sources: dict[str, Any] = {}
    if imports is not None:
        manifest = read_manifest(imports)
        sources = {"manifest_sha256": file_sha256(imports / "manifest.json"), **manifest}
        for entry in map(FileEntry.model_validate, sources.pop("files")):
            copy = target / entry.path
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes((imports / entry.path).read_bytes())
            files.append(entry)
    tasks = sorted({e.task.task_id: e.task for e in accepted}.items())
    (target / TASKS).parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(target / TASKS, [task for _, task in tasks])

    population = engine.population()
    audit = audit_result(ledger)
    sealed = population.complete and enough_correct(audit, len(accepted))
    licenses: Counter[str] = Counter()
    for entry in files:
        licenses[entry.license] += entry.rows
    manifest = {
        "version": config.version,
        "status": "sealed" if sealed else "candidate",
        "campaign": {
            "name": config.campaign,
            "digest": ledger.digest,
            "identity": ledger.identity(),
        },
        "code_commit": commit,
        "sandbox_hash": sandbox_hash(),
        "sampling": {
            "temperatures": config.sample_temperatures,
            "top_p": config.top_p,
            "top_k": config.top_k,
            "max_tokens_per_turn": config.max_tokens_per_turn,
        },
        "teachers": {
            role: teacher.model_dump(mode="json") for role, teacher in config.teachers().items()
        },
        "quotas": config.quotas.model_dump(mode="json") if config.quotas else None,
        "target": config.target_verified,
        "coverage": _coverage(accepted, population.behaviors),
        "dispositions": ledger.totals(),
        "rejections": ledger.reasons(),
        "duplicates": engine.duplicates().describe(),
        "audits": {
            "blocks": len([a for a in ledger.audit_history() if a["decision"]]),
            "blocks_sha256": stable_hash([a["sha256"] for a in ledger.audit_history()]),
            "publication": audit,
        },
        "tasks": {"path": TASKS, "rows": len(tasks), "sha256": file_sha256(target / TASKS)},
        "licenses": dict(sorted(licenses.items())),
        "imports": sources,
        "files": [entry.model_dump(mode="json") for entry in files],
    }
    write_manifest(target, manifest)
    return manifest


# Validation, from the files alone


def _check_kept(
    expected_hash: str, envelope: AttemptEnvelope, namespace: str = ""
) -> tuple[list[str], tuple[str, ...]]:
    """Problems of one published trajectory, and its behavior as the replay shows it."""
    trajectory, label = envelope.trajectory, envelope.task.task_id
    if trajectory is None:
        return [f"{label} has no trajectory"], ()
    label = trajectory.traj_id
    try:
        require_trainable(envelope.task)
        domain = load_domain(envelope.task.domain)
        task = domain.task(envelope.task.template, envelope.task.seed, "train")
        found = judge(envelope, task, namespace=namespace)
        if found["disposition"] is not None:
            return [f"{label} is {found['disposition']}: {', '.join(found['reasons'])}"], ()
        events = replay(envelope, domain).backend.events
    except (SplitError, TranscriptError, KeyError) as error:
        return [f"{label}: {error}"], ()
    problems = []
    if trajectory.sandbox_hash != expected_hash:
        problems.append(f"{label} was made by another sandbox")
    if not trajectory.license or trajectory.source != "teacher":
        problems.append(f"{label} has no license or an unexpected source")
    if prohibited([trajectory.model_id]):
        problems.append(f"{label} comes from a prohibited generator")
    return problems, observed(task, events)


def _check_many(expected_hash: str, namespace: str, envelopes: list[AttemptEnvelope]) -> list[Any]:
    return [_check_kept(expected_hash, envelope, namespace) for envelope in envelopes]


def validate_release(root: Path, evaluation: EvaluationIndex, processes: int = 4) -> list[str]:
    """Replay every kept row and check every claim of the manifest. Needs no teacher."""
    manifest = read_manifest(root)
    if manifest["sandbox_hash"] != sandbox_hash():
        return ["this checkout has another sandbox; use the commit named in the manifest"]
    seen: dict[str, str] = {}
    rows: list[Row] = []
    tasks: dict[str, Task] = {}

    def inspect(entry: FileEntry, records: list[Any]) -> list[str]:
        found = []
        for record in records:
            identifier = row_id(record)
            if identifier in seen:
                found.append(f"{identifier} appears in {seen[identifier]} and {entry.path}")
            seen[identifier] = entry.path
        if entry.kind in ("imports", "import_pairs"):
            return found + [p for record in records for p in example_problems(record, evaluation)]
        if entry.kind == "failures":
            good = [r for r in records if r.trajectory and r.trajectory.verdict.success]
            return found + [f"{row_id(r)} succeeded but is listed as a failure" for r in good]
        namespace = manifest["campaign"]["identity"]["config"].get("namespace", "")
        check = partial(_check_many, manifest["sandbox_hash"], namespace)
        checked = [item for part in run(check, in_chunks(records, 50)) for item in part]
        for record, (problems, behaviors) in zip(records, checked, strict=True):
            found += problems
            if evaluation.hits(record.trajectory.messages if record.trajectory else []):
                found.append(f"{row_id(record)} overlaps an evaluation instruction")
            task = record.task
            tasks[task.task_id] = task
            rows.append(Row(row_id(record), f"{task.domain}/{task.template}", behaviors))
        return found

    with workers(processes) as run:
        found = file_problems(root, manifest, inspect, ignore=[TASKS])
    quotas = Quotas.model_validate(manifest["quotas"]) if manifest["quotas"] else None
    population = Population(rows, max(len(rows), 1), quotas)
    for name, count in population.deficits().items():
        found.append(f"the {name} quota is {count} rows short")
    if max(population.templates.values(), default=0) > population.cap:
        found.append(f"a template has more than {population.cap} rows")
    coverage = manifest["coverage"]
    if coverage["rows"] != len(rows) or coverage["behaviors"] != dict(
        sorted(population.behaviors.items())
    ):
        found.append("the coverage counts in the manifest differ from the rows")
    listed = root / manifest["tasks"]["path"]
    if not listed.exists() or file_sha256(listed) != manifest["tasks"]["sha256"]:
        found.append("the training task list is missing or changed")
    elif read_jsonl(listed, Task) != [task for _, task in sorted(tasks.items())]:
        found.append("the training task list differs from the rows")
    audit = manifest["audits"]["publication"]
    if manifest["status"] == "sealed" and not enough_correct(audit, len(rows)):
        found.append("the version is sealed without a sufficient publication audit")
    return found


# Publication to the private repository


def stage(root: Path, store: BranchStore, evaluation: EvaluationIndex, processes: int = 4) -> str:
    """Upload to a staging branch, download it somewhere else and validate the copy."""
    manifest = read_manifest(root)
    prefix = f"data/{manifest['version']}/"
    paths = [entry["path"] for entry in manifest["files"]] + [TASKS, "manifest.json"]
    head = store.head()
    stale = store.list_files(prefix, head) if head else []
    names = {f"{prefix}{path}": root / path for path in paths}
    message = f"{manifest['version']} {manifest['status']}: {manifest['coverage']['rows']} rows"
    revision = store.commit(names, message, head, [p for p in stale if p not in names])
    with tempfile.TemporaryDirectory() as clean:
        store.download(prefix, Path(clean), revision)
        if found := validate_release(Path(clean) / prefix, evaluation, processes):
            raise ReleaseError("the download is not valid:\n" + "\n".join(found[:20]))
    return revision


def seal(
    root: Path, store: BranchStore, evaluation: EvaluationIndex, processes: int = 4
) -> dict[str, str]:
    """Tag a validated upload. A tag that names other bytes is never moved."""
    manifest = read_manifest(root)
    if manifest["status"] != "sealed":
        raise ReleaseError(
            f"{manifest['version']} is a candidate; finish the quotas and the publication audit"
        )
    revision = stage(root, store, evaluation, processes)
    store.pin(manifest["version"], revision)
    digest = file_sha256(root / "manifest.json")
    return {"tag": manifest["version"], "revision": revision, "manifest_sha256": digest}


# What the next milestones can take

NEEDS = {
    "m3_curve": {"when2call_sft": 1000},
    "m4_mix": {"temper": 4800, "toucan": 1600, "when2call_sft": 800, "xlam": 800},
    "m5_preferences": {"when2call_pref": 2000},
}


def eligibility(temper_rows: int, imports: dict[str, Any]) -> dict[str, Any]:
    """Real counts against what later plans ask for. A larger raw pool is not a substitute."""
    pools = imports["pools"]
    supply = {
        "temper": temper_rows,
        "toucan": pools["toucan"]["stages"]["selected"],
        "when2call_sft": pools["when2call_train_sft"]["stages"]["selected"],
        "when2call_pref": pools["when2call_train_pref"]["stages"]["selected"],
        "xlam": pools["xlam"]["stages"]["selected"],
    }
    return {
        "supply": supply,
        "needs": {
            name: {
                source: {
                    "needed": needed,
                    "available": supply[source],
                    "shortfall": max(0, needed - supply[source]),
                }
                for source, needed in sources.items()
            }
            for name, sources in NEEDS.items()
        },
        "behaviors": {
            name: report["selected_rows"].get("behaviors") or report["selected_rows"]["preferences"]
            for name, report in pools.items()
            if "selected_rows" in report
        },
        "token_lengths": "not measured; M4 counts them per family",
    }
