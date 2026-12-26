"""The campaign ledger: one SQLite file that says what was asked, answered, judged and kept.

The graph checkpoint only remembers where a run stopped. Every count and every row comes from here,
so replaying a graph step cannot inflate anything. Attempts are never edited. A change of mind is a
new disposition with a higher revision.
"""

import fcntl
import json
import sqlite3
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NamedTuple

from temper_sandbox.core.hashing import canonical_json, stable_hash
from temper_sandbox.core.storage import AttemptEnvelope, dump_line

from .llm import RequestLog
from .quotas import Row

LEDGER_FILE, GRAPH_FILE, LOCK_FILE = "ledger.sqlite", "graph.sqlite", "lock"

# Exactly one of these describes each logical attempt at any time.
Disposition = Literal[
    "accepted",
    "deferred",
    "duplicate",
    "contaminated",
    "critique_rejected",
    "verifier_failed",
    "quarantined",
    "audit_rejected",
    "audit_investigate",
    "context_overflow",
    "infrastructure_failure",
]
UNSCORED = frozenset({"context_overflow", "infrastructure_failure"})


class LedgerError(RuntimeError):
    """The ledger refuses an operation that would lose or contradict recorded work."""


class Key(NamedTuple):
    """One logical attempt. The campaign is fixed per file and checked when it opens."""

    task_id: str
    model_id: str
    sample_index: int


@dataclass(frozen=True)
class Judgement:
    """What a batch decided about one attempt."""

    key: Key
    disposition: Disposition
    reasons: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()  # secondary diagnostics, kept whatever the disposition


@dataclass(frozen=True)
class Candidate:
    """A verified, clean and distinct row. It competes for a slot now or later."""

    traj_id: str
    key: Key
    template: str
    instruction: str
    behaviors: tuple[str, ...]
    calls_hash: str
    payload_sha256: str


@dataclass(frozen=True)
class Audit:
    audit_id: str
    block: int
    first_position: int
    last_position: int
    sample: tuple[str, ...]


@dataclass
class BatchResult:
    """Everything that one batch changes. It is written in a single transaction."""

    batch_id: str
    sequence: int
    judgements: list[Judgement] = field(default_factory=list)
    candidates: list[Candidate] = field(default_factory=list)
    accepted: list[tuple[int, str]] = field(default_factory=list)  # (position, trajectory ID)
    removed: list[str] = field(default_factory=list)
    next_position: int = 1
    audits: list[tuple[Audit, dict[str, Any]]] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


SCHEMA = """
CREATE TABLE IF NOT EXISTS campaign (
  id INTEGER PRIMARY KEY CHECK (id = 1), name TEXT NOT NULL, digest TEXT NOT NULL,
  document TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS proposals (
  batch_id TEXT PRIMARY KEY, sequence INTEGER NOT NULL UNIQUE, teacher TEXT NOT NULL,
  document TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS proposed_tasks (
  batch_id TEXT NOT NULL REFERENCES proposals, position INTEGER NOT NULL, task_id TEXT NOT NULL,
  PRIMARY KEY (batch_id, position));
CREATE INDEX IF NOT EXISTS proposed_by_task ON proposed_tasks (task_id);
CREATE TABLE IF NOT EXISTS launches (
  number INTEGER PRIMARY KEY, task_id TEXT NOT NULL, model_id TEXT NOT NULL,
  sample_index INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS launches_by_key ON launches (task_id, model_id, sample_index);
CREATE TABLE IF NOT EXISTS requests (
  number INTEGER PRIMARY KEY, task_id TEXT NOT NULL, model_id TEXT NOT NULL,
  sample_index INTEGER NOT NULL, outcome TEXT NOT NULL, tokens_in INTEGER NOT NULL,
  tokens_out INTEGER NOT NULL, document TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS attempts (
  task_id TEXT NOT NULL, model_id TEXT NOT NULL, sample_index INTEGER NOT NULL,
  traj_id TEXT NOT NULL UNIQUE, template TEXT NOT NULL, success INTEGER NOT NULL,
  temperature REAL NOT NULL, seed INTEGER NOT NULL, sha256 TEXT NOT NULL, envelope TEXT NOT NULL,
  PRIMARY KEY (task_id, model_id, sample_index));
CREATE INDEX IF NOT EXISTS attempts_by_template ON attempts (model_id, template, success);
CREATE TRIGGER IF NOT EXISTS attempts_are_never_edited BEFORE UPDATE ON attempts
  BEGIN SELECT RAISE(ABORT, 'attempt records are never edited'); END;
CREATE TRIGGER IF NOT EXISTS attempts_are_never_deleted BEFORE DELETE ON attempts
  BEGIN SELECT RAISE(ABORT, 'attempt records are never deleted'); END;
CREATE TABLE IF NOT EXISTS failures (
  task_id TEXT NOT NULL, model_id TEXT NOT NULL, sample_index INTEGER NOT NULL,
  number INTEGER NOT NULL, kind TEXT NOT NULL, detail TEXT NOT NULL,
  PRIMARY KEY (task_id, model_id, sample_index, number));
CREATE TABLE IF NOT EXISTS conflicts (
  task_id TEXT NOT NULL, model_id TEXT NOT NULL, sample_index INTEGER NOT NULL,
  sha256 TEXT NOT NULL, envelope TEXT NOT NULL,
  PRIMARY KEY (task_id, model_id, sample_index, sha256));
CREATE TABLE IF NOT EXISTS dispositions (
  task_id TEXT NOT NULL, model_id TEXT NOT NULL, sample_index INTEGER NOT NULL,
  revision INTEGER NOT NULL, disposition TEXT NOT NULL, reasons TEXT NOT NULL,
  flags TEXT NOT NULL, batch_id TEXT NOT NULL,
  PRIMARY KEY (task_id, model_id, sample_index, revision));
CREATE VIEW IF NOT EXISTS current AS
  SELECT d.* FROM dispositions d WHERE revision = (
    SELECT MAX(revision) FROM dispositions x WHERE x.task_id = d.task_id
    AND x.model_id = d.model_id AND x.sample_index = d.sample_index);
CREATE TABLE IF NOT EXISTS candidates (
  number INTEGER PRIMARY KEY, traj_id TEXT NOT NULL UNIQUE REFERENCES attempts (traj_id),
  document TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS accepted (
  position INTEGER PRIMARY KEY, traj_id TEXT NOT NULL UNIQUE REFERENCES candidates (traj_id),
  batch_id TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audits (
  audit_id TEXT PRIMARY KEY, block INTEGER NOT NULL UNIQUE, document TEXT NOT NULL,
  batch_id TEXT);
CREATE TABLE IF NOT EXISTS audit_decisions (
  audit_id TEXT PRIMARY KEY REFERENCES audits, sha256 TEXT NOT NULL, document TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS publication_audits (
  round INTEGER PRIMARY KEY, population_sha256 TEXT NOT NULL UNIQUE, sample TEXT NOT NULL,
  document TEXT);
CREATE TABLE IF NOT EXISTS batch_commits (
  batch_id TEXT PRIMARY KEY REFERENCES proposals, sequence INTEGER NOT NULL UNIQUE,
  next_position INTEGER NOT NULL, summary TEXT NOT NULL);
"""


@contextmanager
def single_writer(directory: Path) -> Iterator[None]:
    """Hold the campaign's lock file. The system releases it even after a crash."""
    with open(directory / LOCK_FILE, "w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise LedgerError(f"another process is working on {directory}") from None
        yield


class Ledger:
    def __init__(self, path: Path, name: str, identity: dict[str, Any]) -> None:
        self.path = path
        self._candidates: dict[str, Candidate] = {}
        self._db = sqlite3.connect(path, isolation_level=None, timeout=30)
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA synchronous = FULL")
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(SCHEMA)
        self.digest = stable_hash(identity)
        saved = self._one("SELECT digest, document FROM campaign")
        if saved is None:
            values = (name, self.digest, canonical_json(identity))
            self._db.execute("INSERT INTO campaign VALUES (1, ?, ?, ?)", values)
        elif saved[0] != self.digest:
            changed = _differences(json.loads(saved[1]), identity)
            raise LedgerError(
                f"{path} holds another campaign; these inputs changed: {', '.join(changed)}. "
                "Start a new campaign name or restore the old configuration"
            )

    def close(self) -> None:
        self._db.close()

    def _one(self, query: str, values: Iterable[Any] = ()) -> Any:
        return self._db.execute(query, tuple(values)).fetchone()

    def _all(self, query: str, values: Iterable[Any] = ()) -> list[Any]:
        return self._db.execute(query, tuple(values)).fetchall()

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")

    def integrity(self) -> str:
        return self._one("PRAGMA integrity_check")[0]

    def identity(self) -> dict[str, Any]:
        return json.loads(self._one("SELECT document FROM campaign")[0])

    # Proposals

    def commits(self) -> int:
        return self._one("SELECT COUNT(*) FROM batch_commits")[0]

    def committed(self, batch_id: str) -> bool:
        return self._one("SELECT 1 FROM batch_commits WHERE batch_id = ?", [batch_id]) is not None

    def proposal(self, sequence: int) -> dict[str, Any] | None:
        row = self._one("SELECT document FROM proposals WHERE sequence = ?", [sequence])
        return json.loads(row[0]) if row else None

    def save_proposal(self, proposal: dict[str, Any]) -> None:
        """Keep the order of tasks before anything is sent. A saved proposal is never replaced."""
        batch_id = proposal["batch_id"]
        with self._transaction():
            self._db.execute(
                "INSERT INTO proposals VALUES (?, ?, ?, ?)",
                (batch_id, proposal["sequence"], proposal["teacher"], canonical_json(proposal)),
            )
            self._db.executemany(
                "INSERT INTO proposed_tasks VALUES (?, ?, ?)",
                [(batch_id, i, w["task"]["task_id"]) for i, w in enumerate(proposal["work"])],
            )

    def was_proposed(self, task_id: str) -> bool:
        return self._one("SELECT 1 FROM proposed_tasks WHERE task_id = ?", [task_id]) is not None

    # Attempts

    def launch(self, key: Key) -> None:
        self._db.execute("INSERT INTO launches VALUES (NULL, ?, ?, ?)", key)

    def log_request(self, key: Key, log: RequestLog) -> None:
        document = canonical_json({k: v for k, v in vars(log).items() if v is not None})
        self._db.execute(
            "INSERT INTO requests VALUES (NULL, ?, ?, ?, ?, ?, ?, ?)",
            (*key, log.outcome, log.tokens_in, log.tokens_out, document),
        )

    def record_attempt(
        self, key: Key, envelope: AttemptEnvelope, temperature: float, seed: int
    ) -> bool:
        """Store a scored episode once. A different second answer is set aside for inspection."""
        trajectory = envelope.trajectory
        if trajectory is None:
            raise LedgerError(f"{key} has no trajectory to store")
        text = dump_line(envelope)
        digest = stable_hash(envelope.model_dump(mode="json"))
        saved = self._one(
            "SELECT sha256 FROM attempts WHERE task_id = ? AND model_id = ? AND sample_index = ?",
            key,
        )
        if saved is not None:
            if saved[0] != digest:
                self._db.execute(
                    "INSERT OR IGNORE INTO conflicts VALUES (?, ?, ?, ?, ?)", (*key, digest, text)
                )
            return False
        task = envelope.task
        self._db.execute(
            "INSERT INTO attempts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                *key,
                trajectory.traj_id,
                f"{task.domain}/{task.template}",
                trajectory.verdict.success,
                temperature,
                seed,
                digest,
                text,
            ),
        )
        return True

    def record_failure(self, key: Key, kind: str, detail: str) -> None:
        self._db.execute(
            "INSERT INTO failures SELECT ?1, ?2, ?3, COUNT(*) + 1, ?4, ?5 FROM failures "
            "WHERE task_id = ?1 AND model_id = ?2 AND sample_index = ?3",
            (*key, kind, detail[:500]),
        )

    def attempt(self, key: Key) -> AttemptEnvelope | None:
        row = self._one(
            "SELECT envelope FROM attempts WHERE task_id = ? AND model_id = ? AND sample_index = ?",
            key,
        )
        return AttemptEnvelope.model_validate_json(row[0]) if row else None

    def envelope(self, traj_id: str) -> AttemptEnvelope:
        row = self._one("SELECT envelope FROM attempts WHERE traj_id = ?", [traj_id])
        if row is None:
            raise LedgerError(f"no attempt has trajectory ID {traj_id}")
        return AttemptEnvelope.model_validate_json(row[0])

    def payload_sha256(self, key: Key) -> str:
        return self._one(
            "SELECT sha256 FROM attempts WHERE task_id = ? AND model_id = ? AND sample_index = ?",
            key,
        )[0]

    def failures(self, key: Key) -> list[tuple[str, str]]:
        return self._all(
            "SELECT kind, detail FROM failures WHERE task_id = ? AND model_id = ? "
            "AND sample_index = ? ORDER BY number",
            key,
        )

    def failed_in_open_batch(self, key: Key) -> bool:
        """Whether the open batch already gave up on this key. A replay must not ask again."""
        judged = self._one(
            "SELECT COUNT(*) FROM dispositions WHERE task_id = ? AND model_id = ? "
            "AND sample_index = ?",
            key,
        )[0]
        return len(self.failures(key)) > judged

    def retryable(self, model_id: str, retries: int) -> list[Key]:
        """Keys that only ever hit infrastructure trouble and may be asked again."""
        rows = self._all(
            "SELECT c.task_id, c.model_id, c.sample_index FROM current c WHERE c.model_id = ? "
            "AND c.disposition = 'infrastructure_failure' AND c.revision <= ? "
            "ORDER BY c.task_id, c.sample_index",
            [model_id, retries],
        )
        return [Key(*row) for row in rows]

    # Rows

    def candidates(self) -> list[Candidate]:
        """Every row that passed all gates, in commit order.

        These rows never change, so each is read once. The GPU waits while the engine thinks.
        """
        rows = self._all(
            "SELECT document FROM candidates WHERE number > ? ORDER BY number",
            [len(self._candidates)],
        )
        for (text,) in rows:
            row = _candidate(json.loads(text))
            self._candidates[row.traj_id] = row
        return list(self._candidates.values())

    def _known(self, traj_ids: list[str]) -> list[Candidate]:
        if any(traj_id not in self._candidates for traj_id in traj_ids):
            self.candidates()
        return [self._candidates[traj_id] for traj_id in traj_ids]

    def accepted(self) -> list[tuple[int, Candidate]]:
        rows = self._all("SELECT position, traj_id FROM accepted ORDER BY position")
        found = self._known([traj_id for _, traj_id in rows])
        return [(position, row) for (position, _), row in zip(rows, found, strict=True)]

    def population(self) -> list[Row]:
        return [Row(c.traj_id, c.template, c.behaviors) for _, c in self.accepted()]

    def reserve(self) -> list[Row]:
        """Good rows without a slot, oldest first."""
        rows = self._all(
            "SELECT c.traj_id FROM candidates c JOIN attempts a USING (traj_id) JOIN current d "
            "ON d.task_id = a.task_id AND d.model_id = a.model_id "
            "AND d.sample_index = a.sample_index WHERE d.disposition = 'deferred' "
            "ORDER BY c.number"
        )
        found = self._known([traj_id for (traj_id,) in rows])
        return [Row(c.traj_id, c.template, c.behaviors) for c in found]

    def next_position(self) -> int:
        row = self._one("SELECT next_position FROM batch_commits ORDER BY sequence DESC LIMIT 1")
        return row[0] if row else 1

    def key_of(self, traj_id: str) -> Key:
        row = self._one(
            "SELECT task_id, model_id, sample_index FROM attempts WHERE traj_id = ?", [traj_id]
        )
        if row is None:
            raise LedgerError(f"no attempt has trajectory ID {traj_id}")
        return Key(*row)

    # Audits

    def open_audit(self, audit: Audit) -> Audit:
        """Persist a sample before anyone sees it. Opening the same block again returns it."""
        self._db.execute(
            "INSERT OR IGNORE INTO audits VALUES (?, ?, ?, NULL)",
            (audit.audit_id, audit.block, canonical_json(vars(audit))),
        )
        return self.audit(audit.audit_id)

    def audit(self, audit_id: str) -> Audit:
        row = self._one("SELECT document FROM audits WHERE audit_id = ?", [audit_id])
        if row is None:
            raise LedgerError(f"there is no audit {audit_id}")
        values = json.loads(row[0])
        return Audit(**{**values, "sample": tuple(values["sample"])})

    def finished_audits(self) -> int:
        return self._one("SELECT COUNT(*) FROM audits WHERE batch_id IS NOT NULL")[0]

    def submit_decision(self, audit_id: str, decision: dict[str, Any]) -> bool:
        """Store a reviewer's decision. Sending the same one again changes nothing."""
        self.audit(audit_id)
        digest = stable_hash(decision)
        saved = self._one("SELECT sha256 FROM audit_decisions WHERE audit_id = ?", [audit_id])
        if saved is None:
            values = (audit_id, digest, canonical_json(decision))
            self._db.execute("INSERT INTO audit_decisions VALUES (?, ?, ?)", values)
            return True
        if saved[0] != digest:
            raise LedgerError(f"{audit_id} already has a different decision")
        return False

    def decision(self, audit_id: str) -> dict[str, Any] | None:
        row = self._one("SELECT document FROM audit_decisions WHERE audit_id = ?", [audit_id])
        return json.loads(row[0]) if row else None

    def audit_history(self) -> list[dict[str, Any]]:
        rows = self._all(
            "SELECT a.document, a.batch_id, d.document, d.sha256 FROM audits a "
            "LEFT JOIN audit_decisions d USING (audit_id) ORDER BY a.block"
        )
        return [
            {
                "audit": json.loads(audit),
                "batch_id": batch,
                "decision": json.loads(decision) if decision else None,
                "sha256": digest,
            }
            for audit, batch, decision, digest in rows
        ]

    def population_sha256(self) -> str:
        return stable_hash([row.traj_id for _, row in self.accepted()])

    def open_publication(self, sample: tuple[str, ...]) -> Audit:
        """Fix the sample for the population as it is now. A changed population starts a round."""
        population = self.population_sha256()
        self._db.execute(
            "INSERT OR IGNORE INTO publication_audits "
            "SELECT COALESCE(MAX(round), 0) + 1, ?, ?, NULL FROM publication_audits",
            (population, canonical_json(sample)),
        )
        number, saved = self._one(
            "SELECT round, sample FROM publication_audits WHERE population_sha256 = ?",
            [population],
        )
        return Audit(f"publication-{number}", number, 1, len(sample), tuple(json.loads(saved)))

    def finish_publication(self, audit: Audit, decision: dict[str, Any]) -> bool:
        """Keep the first result of a round and take rejected rows out of the population."""
        saved = self._one("SELECT document FROM publication_audits WHERE round = ?", [audit.block])
        document = canonical_json(decision)
        if saved[0] is not None:
            if saved[0] != document:
                raise LedgerError(f"{audit.audit_id} already has a different result")
            return False
        with self._transaction():
            self._db.execute(
                "UPDATE publication_audits SET document = ? WHERE round = ?",
                (document, audit.block),
            )
            for row in decision["rows"]:
                if row["decision"] == "accept":
                    continue
                self._db.execute("DELETE FROM accepted WHERE traj_id = ?", (row["traj_id"],))
                name: Disposition = (
                    "audit_rejected" if row["decision"] == "reject" else "audit_investigate"
                )
                reasons = (audit.audit_id, *row["defects"])
                item = Judgement(self.key_of(row["traj_id"]), name, reasons)
                self._judge(item, audit.audit_id)
        return True

    def publication_history(self) -> list[dict[str, Any]]:
        rows = self._all("SELECT * FROM publication_audits ORDER BY round")
        return [
            {
                "round": number,
                "population_sha256": population,
                "sample": json.loads(sample),
                "decision": json.loads(document) if document else None,
            }
            for number, population, sample, document in rows
        ]

    # Commit

    def _judge(self, item: Judgement, batch_id: str) -> None:
        self._db.execute(
            "INSERT INTO dispositions SELECT ?1, ?2, ?3, COUNT(*) + 1, ?4, ?5, ?6, ?7 "
            "FROM dispositions WHERE task_id = ?1 AND model_id = ?2 AND sample_index = ?3",
            (
                *item.key,
                item.disposition,
                canonical_json(item.reasons),
                canonical_json(item.flags),
                batch_id,
            ),
        )

    def commit(self, result: BatchResult) -> bool:
        """Apply a batch once. Returns False when it was already applied."""
        with self._transaction():
            if self.committed(result.batch_id):
                return False
            if result.sequence != self.commits() + 1:
                raise LedgerError(
                    f"batch {result.sequence} cannot follow {self.commits()} commits; restore the "
                    "ledger and the graph from the same snapshot"
                )
            for row in result.candidates:
                self._db.execute(
                    "INSERT INTO candidates VALUES (NULL, ?, ?)",
                    (row.traj_id, canonical_json(vars(row))),
                )
            for traj_id in result.removed:
                self._db.execute("DELETE FROM accepted WHERE traj_id = ?", (traj_id,))
            for position, traj_id in result.accepted:
                self._db.execute(
                    "INSERT INTO accepted VALUES (?, ?, ?)", (position, traj_id, result.batch_id)
                )
            for item in result.judgements:
                self._judge(item, result.batch_id)
            for audit, decision in result.audits:
                saved = self.decision(audit.audit_id)
                if saved is None:
                    self._db.execute(
                        "INSERT INTO audit_decisions VALUES (?, ?, ?)",
                        (audit.audit_id, stable_hash(decision), canonical_json(decision)),
                    )
                elif saved != decision:
                    raise LedgerError(f"{audit.audit_id} was decided differently")
                self._db.execute(
                    "UPDATE audits SET batch_id = ? WHERE audit_id = ?",
                    (result.batch_id, audit.audit_id),
                )
            self._db.execute(
                "INSERT INTO batch_commits VALUES (?, ?, ?, ?)",
                (
                    result.batch_id,
                    result.sequence,
                    result.next_position,
                    canonical_json(result.summary),
                ),
            )
        return True

    # Reports

    def dispositions(self) -> dict[Key, tuple[str, list[str], list[str]]]:
        rows = self._all(
            "SELECT task_id, model_id, sample_index, disposition, reasons, flags FROM current "
            "ORDER BY task_id, model_id, sample_index"
        )
        return {
            Key(task, model, index): (name, json.loads(reasons), json.loads(flags))
            for task, model, index, name, reasons, flags in rows
        }

    def totals(self) -> dict[str, int]:
        rows = self._all("SELECT disposition, COUNT(*) FROM current GROUP BY disposition")
        return dict(sorted(rows))

    def reasons(self) -> dict[str, dict[str, int]]:
        found: dict[str, Counter[str]] = {}
        for name, reasons, _ in self.dispositions().values():
            found.setdefault(name, Counter()).update(set(reasons))
        return {name: dict(counts.most_common()) for name, counts in sorted(found.items())}

    def yields(self, model_id: str) -> dict[str, tuple[int, int]]:
        """Per template: verified successes and scored attempts, before deduplication."""
        rows = self._all(
            "SELECT template, SUM(success), COUNT(*) FROM attempts WHERE model_id = ? "
            "GROUP BY template ORDER BY template",
            [model_id],
        )
        return {template: (passed, scored) for template, passed, scored in rows}

    def recent_gains(self, batches: int) -> list[int]:
        rows = self._all(
            "SELECT summary FROM batch_commits ORDER BY sequence DESC LIMIT ?", [batches]
        )
        return [json.loads(text)["accepted"] for (text,) in rows]

    def usage(self) -> dict[str, int]:
        launches, keys = self._one(
            "SELECT COUNT(*), COUNT(DISTINCT task_id || '|' || model_id || '|' || sample_index) "
            "FROM launches"
        )
        requests, tokens_in, tokens_out = self._one(
            "SELECT COUNT(*), COALESCE(SUM(tokens_in), 0), COALESCE(SUM(tokens_out), 0) "
            "FROM requests"
        )
        return {
            "logical_attempts": keys,
            "launches": launches,
            "repeated_launches": launches - keys,
            "stored_attempts": self._one("SELECT COUNT(*) FROM attempts")[0],
            "conflicting_payloads": self._one("SELECT COUNT(*) FROM conflicts")[0],
            "requests": requests,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
        }

    def request_logs(self) -> list[dict[str, Any]]:
        rows = self._all("SELECT document FROM requests ORDER BY number")
        return [json.loads(text) for (text,) in rows]

    def check(self) -> None:
        """Totals must reconcile: every committed key has one current disposition."""
        launched = {
            Key(*row)
            for row in self._all("SELECT DISTINCT task_id, model_id, sample_index FROM launches")
        }
        judged = self.dispositions()
        accepted = {key for key, (name, *_) in judged.items() if name == "accepted"}
        rows = {candidate.key for _, candidate in self.accepted()}
        if accepted != rows:
            raise LedgerError("the accepted table and the dispositions disagree")
        if self.proposal(self.commits() + 1) is None and launched - judged.keys():
            raise LedgerError(f"{len(launched - judged.keys())} attempts have no disposition")

    def fingerprint(self) -> dict[str, Any]:
        """Everything that must not depend on interruptions. Costs are left out on purpose."""
        accepted = self.accepted()
        attempts = self._all(
            "SELECT task_id, model_id, sample_index, sha256 FROM attempts "
            "ORDER BY task_id, model_id, sample_index"
        )
        audits = [[item["audit"], item["sha256"]] for item in self.audit_history()]
        judged = [[*key, *value] for key, value in self.dispositions().items()]
        failed = self._all(
            "SELECT task_id, model_id, sample_index, kind FROM failures "
            "ORDER BY task_id, model_id, sample_index, number"
        )
        behaviors = Counter(b for _, row in accepted for b in row.behaviors)
        return {
            "attempt_keys": len(attempts),
            "attempts_sha256": stable_hash(attempts),
            "dispositions": self.totals(),
            "dispositions_sha256": stable_hash(judged),
            "accepted": len(accepted),
            "accepted_sha256": stable_hash([[p, r.traj_id, r.payload_sha256] for p, r in accepted]),
            "quota_counts": dict(sorted(behaviors.items())),
            "failures": len(failed),
            "failures_sha256": stable_hash(failed),
            "audits": len(audits),
            "audits_sha256": stable_hash(audits),
            "cursor": {"batches": self.commits(), "next_position": self.next_position()},
        }


def _candidate(values: dict[str, Any]) -> Candidate:
    return Candidate(
        **{**values, "key": Key(*values["key"]), "behaviors": tuple(values["behaviors"])}
    )


def _differences(old: Any, new: Any, prefix: str = "") -> list[str]:
    if isinstance(old, dict) and isinstance(new, dict):
        return [
            line
            for key in sorted(old.keys() | new.keys())
            for line in _differences(old.get(key), new.get(key), f"{prefix}{key}.")
        ]
    return [] if canonical_json(old) == canonical_json(new) else [prefix.rstrip(".")]
