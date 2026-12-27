"""Copies of the campaign's two databases that can be restored on another machine.

The graph file is always copied before the ledger. The ledger can therefore only be ahead of the
graph, which startup handles by skipping work that is already committed. The opposite order could
lose a batch.
"""

import hashlib
import json
import shutil
import sqlite3
import tempfile
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

from .remote import BranchStore
from .store import GRAPH_FILE, LEDGER_FILE, single_writer

MANIFEST = "manifest.json"
STEP = "SELECT COALESCE(MAX(json_extract(metadata, '$.step')), 0) FROM checkpoints"
FOLDER = "snapshots"
KEEP = 3


class SnapshotError(RuntimeError):
    """No valid snapshot can be taken or restored."""


def _digest(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _copy(source: Path, target: Path) -> None:
    """SQLite's own backup, which is consistent while the database is in use."""
    with (
        closing(sqlite3.connect(f"file:{source}?mode=ro", uri=True)) as old,
        closing(sqlite3.connect(target)) as new,
    ):
        old.backup(new)
        if new.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise SnapshotError(f"the copy of {source.name} is damaged")


def _forget_history(path: Path) -> None:
    """Keep the newest checkpoint of the copied graph. The older ones only serve time travel."""
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        for table in ("writes", "checkpoints"):
            db.execute(
                f"DELETE FROM {table} WHERE checkpoint_id < (SELECT MAX(checkpoint_id) "
                f"FROM checkpoints c WHERE c.thread_id = {table}.thread_id "
                f"AND c.checkpoint_ns = {table}.checkpoint_ns)"
            )
        db.execute("VACUUM")


def _count(path: Path, query: str) -> int:
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        return db.execute(query).fetchone()[0]


def watermark(directory: Path) -> dict[str, int]:
    """How far a pair of files got. Used to state what a restore loses."""
    ledger, graph = directory / LEDGER_FILE, directory / GRAPH_FILE
    return {
        "batches": _count(ledger, "SELECT COUNT(*) FROM batch_commits"),
        "attempts": _count(ledger, "SELECT COUNT(*) FROM attempts"),
        "accepted": _count(ledger, "SELECT COUNT(*) FROM accepted"),
        "graph_step": _count(graph, STEP),
    }


def take(directory: Path, target: Path, campaign_digest: str) -> dict[str, Any]:
    """Write both copies and a manifest into an empty directory."""
    target.mkdir(parents=True, exist_ok=True)
    for name in (GRAPH_FILE, LEDGER_FILE):  # the order matters, see above
        _copy(directory / name, target / name)
    _forget_history(target / GRAPH_FILE)
    manifest = {
        "campaign_digest": campaign_digest,
        "watermark": watermark(target),
        "files": {
            name: {"sha256": _digest(target / name), "bytes": (target / name).stat().st_size}
            for name in (GRAPH_FILE, LEDGER_FILE)
        },
    }
    (target / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True), "utf-8")
    return manifest


def _folders(store: BranchStore, revision: str | None = None) -> list[str]:
    names = {path.split("/")[1] for path in store.list_files(f"{FOLDER}/", revision)}
    return sorted(names)


def push(
    directory: Path,
    store: BranchStore,
    campaign_digest: str,
    hook: Callable[[str], None] = lambda name: None,
) -> dict[str, Any]:
    """Upload one snapshot as a single commit and drop all but the newest few."""
    head = store.head()
    existing = _folders(store, head) if head else []
    number = int(existing[-1]) + 1 if existing else 1
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        staged = Path(scratch)
        manifest = take(directory, staged, campaign_digest)
        hook("snapshot_staged")
        folder = f"{FOLDER}/{number:06d}"
        files = {f"{folder}/{name}": staged / name for name in (*manifest["files"], MANIFEST)}
        stale = [
            path
            for old in existing[: max(0, len(existing) + 1 - KEEP)]
            for path in store.list_files(f"{FOLDER}/{old}/", head)
        ]
        mark = manifest["watermark"]
        message = f"snapshot {number}: {mark['accepted']} rows after {mark['batches']} batches"
        revision = store.commit(files, message, head, stale)
    return {"number": number, "revision": revision, **manifest}


def _problem(folder: Path, campaign_digest: str) -> str | None:
    try:
        manifest = json.loads((folder / MANIFEST).read_text("utf-8"))
        if manifest["campaign_digest"] != campaign_digest:
            return "it belongs to another campaign"
        for name, entry in manifest["files"].items():
            if _digest(folder / name) != entry["sha256"]:
                return f"{name} does not match its checksum"
            with closing(sqlite3.connect(folder / name)) as db:
                if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    return f"{name} fails its integrity check"
    except (OSError, KeyError, ValueError, sqlite3.DatabaseError) as error:
        return f"{type(error).__name__}: {error}"
    return None


def restore(store: BranchStore, directory: Path, campaign_digest: str) -> dict[str, Any]:
    """Put the newest valid snapshot into a directory that holds no campaign yet."""
    directory.mkdir(parents=True, exist_ok=True)
    with single_writer(directory):
        return _restore(store, directory, campaign_digest)


def _restore(store: BranchStore, directory: Path, campaign_digest: str) -> dict[str, Any]:
    present = [name for name in (LEDGER_FILE, GRAPH_FILE) if (directory / name).exists()]
    if present:
        raise SnapshotError(f"{directory} already holds {', '.join(present)}")
    head = store.head()
    skipped: dict[str, str] = {}
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        for number in reversed(_folders(store, head) if head else []):
            store.download(f"{FOLDER}/{number}/", Path(scratch), head)
            folder = Path(scratch) / FOLDER / number
            reason = _problem(folder, campaign_digest)
            if reason is not None:
                skipped[number] = reason
                continue
            for name in (GRAPH_FILE, LEDGER_FILE):
                shutil.move(folder / name, directory / name)
            manifest = json.loads((folder / MANIFEST).read_text("utf-8"))
            return {"number": int(number), "revision": head, "skipped": skipped, **manifest}
    raise SnapshotError(f"no valid snapshot found; skipped {skipped or 'none'}")
