"""Local launch ledger: reservations, handles and settled charges.

SQLite serializes writers, so two launches can never both spend the same remaining balance. Keep
the file on a local disk. Network and Windows-mounted drives do not lock reliably.
"""

import json
import os
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from .money import format_usd
from .resolve import LaunchRefusedError, SubmissionPlan

TERMINAL = ("done", "failed", "stopped")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS attempts (
  attempt_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  job TEXT NOT NULL,
  kind TEXT NOT NULL,
  provider TEXT NOT NULL,
  state TEXT NOT NULL,
  handle TEXT,
  month TEXT NOT NULL,
  created_at TEXT NOT NULL,
  stop_at TEXT NOT NULL,
  rate_per_hour INTEGER NOT NULL,
  reserved INTEGER NOT NULL,
  settled INTEGER,
  training_fields TEXT NOT NULL,
  detail TEXT NOT NULL DEFAULT '{}'
)
"""


class AmbiguousReferenceError(RuntimeError):
    """A name matches several runs."""


def default_state_dir() -> Path:
    configured = os.environ.get("TEMPER_STATE_DIR")
    if configured:
        return Path(configured)
    return Path.home() / ".local" / "state" / "temper"


class Ledger:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        with self._connect() as db:
            db.execute(_SCHEMA)

    @contextmanager
    def _connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self._path, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    @staticmethod
    def _committed(db: sqlite3.Connection, column: str, value: str) -> int:
        query = (
            f"SELECT COALESCE(SUM(COALESCE(settled, reserved)), 0) FROM attempts WHERE {column}=?"
        )
        return db.execute(query, (value,)).fetchone()[0]

    def monthly_remaining(self, cap: int, now: datetime) -> int:
        with self._connect() as db:
            return cap - self._committed(db, "month", now.strftime("%Y-%m"))

    def run_spend(self, run_id: str) -> int:
        with self._connect() as db:
            return self._committed(db, "run_id", run_id)

    def reserve(self, plan: SubmissionPlan, cap: int) -> None:
        """Record the attempt and its worst-case cost, or refuse. Balances are read again here."""
        job, month = plan.job, plan.submitted_at.strftime("%Y-%m")
        with self._connect(write=True) as db:
            live = db.execute(
                "SELECT attempt_id, state FROM attempts WHERE run_id=? AND state NOT IN (?,?,?)",
                (job.run_id, *TERMINAL),
            ).fetchone()
            if live:
                raise LaunchRefusedError(
                    f"run {job.run_id} already has attempt {live['attempt_id']} "
                    f"in state {live['state']}; stop it before starting another"
                )
            remaining = cap - self._committed(db, "month", month)
            if plan.reserved > remaining:
                raise LaunchRefusedError(
                    f"monthly_balance has {format_usd(remaining)} left and this launch "
                    f"reserves {format_usd(plan.reserved)}"
                )
            db.execute(
                "INSERT INTO attempts (attempt_id, run_id, job, kind, provider, state, month, "
                "created_at, stop_at, rate_per_hour, reserved, training_fields) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    job.attempt_id,
                    job.run_id,
                    job.name,
                    job.kind,
                    job.provider,
                    "submitting",
                    month,
                    plan.submitted_at.isoformat(),
                    plan.stop_at.isoformat(),
                    plan.rate.total,
                    plan.reserved,
                    json.dumps(job.training_fields, sort_keys=True),
                ),
            )

    def update(
        self,
        attempt_id: str,
        *,
        state: str | None = None,
        handle: str | None = None,
        settled: int | None = None,
        detail: Mapping[str, Any] | None = None,
    ) -> None:
        values = {
            "state": state,
            "handle": handle,
            "settled": settled,
            "detail": json.dumps(detail, sort_keys=True) if detail is not None else None,
        }
        changes = {key: value for key, value in values.items() if value is not None}
        if not changes:
            return
        assignments = ", ".join(f"{key}=?" for key in changes)
        with self._connect(write=True) as db:
            updated = db.execute(
                f"UPDATE attempts SET {assignments} WHERE attempt_id=?",
                (*changes.values(), attempt_id),
            )
            if updated.rowcount != 1:
                raise KeyError(attempt_id)

    def place(self, attempt_id: str, handle: str) -> None:
        """Record an allocation. It withdraws any earlier guess that the attempt cost nothing."""
        with self._connect(write=True) as db:
            updated = db.execute(
                "UPDATE attempts SET handle=?, state='queued', settled=NULL WHERE attempt_id=?",
                (handle, attempt_id),
            )
            if updated.rowcount != 1:
                raise KeyError(attempt_id)

    def attempts(self, since: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM attempts WHERE created_at >= ? ORDER BY created_at, attempt_id",
                (since or "",),
            ).fetchall()
        return [dict(row) for row in rows]

    def saved_fields(self, run_id: str) -> dict[str, Any] | None:
        """Training settings of the first attempt, which define the run."""
        for row in self.attempts():
            if row["run_id"] == run_id:
                return json.loads(row["training_fields"])
        return None

    def find(self, reference: str) -> dict[str, Any]:
        """Look up the newest attempt by attempt ID, run ID or job name."""
        rows = self.attempts()
        for column in ("attempt_id", "run_id", "job"):
            matches = [row for row in rows if row[column] == reference]
            if not matches:
                continue
            runs = sorted({row["run_id"] for row in matches})
            live = [row for row in matches if row["state"] not in TERMINAL]
            if len(runs) > 1 and len({row["run_id"] for row in live}) != 1:
                raise AmbiguousReferenceError(f"{reference} matches runs {runs}; pass a run ID")
            return (live or matches)[-1]
        raise KeyError(f"no attempt matches {reference}")
