"""Portable checkpoints: a payload commit, then a checksummed manifest commit.

A step counts as complete only when its manifest exists and every listed file matches its size and
SHA-256 digest. A crash between the two commits leaves a directory without a manifest, which
restore ignores.
"""

import hashlib
import json
import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .identity import digest, require_compatible
from .store import CheckpointStore, StaleWriterError

MANIFEST = "manifest.json"
BEGUN = "training.json"
FORMAT = 1
_STEP = re.compile(r"^checkpoints/step-(\d{6,})/manifest\.json$")


class NoRecoveryPointError(RuntimeError):
    """The run has history but no complete checkpoint that passes verification."""


class ConflictingCheckpointError(RuntimeError):
    """Two attempts produced different content for the same global step."""


class CorruptCheckpointError(RuntimeError):
    """A file does not match the manifest."""


def step_dir(step: int) -> str:
    return f"checkpoints/step-{step:06d}"


def _files(directory: Path) -> dict[str, Path]:
    return {
        path.relative_to(directory).as_posix(): path
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _sha256(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True)
class Position:
    """Where the next update starts."""

    global_step: int
    next_input_offset: int
    epoch: int


@dataclass(frozen=True)
class Restored:
    directory: Path
    manifest: dict[str, Any]
    revision: str
    rejected: dict[int, str] = field(default_factory=dict)

    @property
    def step(self) -> int:
        return self.manifest["global_step"]


def build_manifest(
    directory: Path,
    *,
    position: Position,
    identity: Mapping[str, Any],
    attempt_id: str,
    parent_revision: str | None,
    rng_files: list[str],
) -> dict[str, Any]:
    files = {
        name: {"bytes": path.stat().st_size, "sha256": _sha256(path)}
        for name, path in _files(directory).items()
    }
    if not files:
        raise ValueError("refusing to publish an empty checkpoint")
    missing = [name for name in rng_files if name not in files]
    if missing:
        raise ValueError(f"RNG state files are missing from the checkpoint: {missing}")
    return {
        "format": FORMAT,
        "global_step": position.global_step,
        "next_input_offset": position.next_input_offset,
        "epoch": position.epoch,
        "attempt_id": attempt_id,
        "parent_revision": parent_revision,
        "rng_files": sorted(rng_files),
        "training_identity": dict(identity),
        "training_identity_sha256": digest(dict(identity)),
        "files": files,
    }


def verify_directory(directory: Path, manifest: Mapping[str, Any]) -> None:
    for name, expected in manifest["files"].items():
        path = directory / name
        if not path.is_file():
            raise CorruptCheckpointError(f"{name} is missing")
        size = path.stat().st_size
        if size != expected["bytes"]:
            raise CorruptCheckpointError(f"{name} has {size} bytes, expected {expected['bytes']}")
        actual = _sha256(path)
        if actual != expected["sha256"]:
            raise CorruptCheckpointError(
                f"{name} has digest {actual}, expected {expected['sha256']}"
            )


class CheckpointWriter:
    """The single writer of a run branch during one attempt."""

    def __init__(
        self,
        store: CheckpointStore,
        *,
        attempt_id: str,
        identity: Mapping[str, Any],
        restored: Restored | None = None,
        keep: int = 2,
    ) -> None:
        if keep < 1:
            raise ValueError("at least one recovery point must be kept")
        self._store = store
        self._attempt = attempt_id
        self._identity = dict(identity)
        self._keep = keep
        # Build on the restored revision. If the branch moved since, another writer exists.
        self._head = restored.revision if restored else store.head()

    @property
    def head(self) -> str | None:
        return self._head

    def begin(self, first_step: int) -> None:
        """Record that this attempt is about to change weights. Call before the first update."""
        body = json.dumps({"attempt_id": self._attempt, "first_step": first_step}).encode("utf-8")
        self._head = self._store.commit(
            {f"attempts/{self._attempt}/{BEGUN}": body}, f"begin {self._attempt}", self._head
        )

    def save(self, directory: Path, position: Position, rng_files: list[str]) -> str:
        """Publish one complete checkpoint and return the revision that contains it."""
        prefix = step_dir(position.global_step)
        manifest = build_manifest(
            directory,
            position=position,
            identity=self._identity,
            attempt_id=self._attempt,
            parent_revision=self._head,
            rng_files=rng_files,
        )
        existing = self._existing_manifest(prefix)
        if existing is not None and self._is_intact(prefix, existing):
            return self._acknowledge(existing, manifest, prefix)
        # Whatever remains here is an interrupted upload or a corrupt step. Replace it, manifest
        # included, so the step is incomplete until the new payload has landed.
        stale = self._store.list_files(prefix + "/")
        payload = {f"{prefix}/{name}": path for name, path in _files(directory).items()}
        self._head = self._store.commit(
            payload,
            f"{prefix}: payload from {self._attempt}",
            self._head,
            delete=[path for path in stale if path not in payload],
        )
        body = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
        self._head = self._store.commit(
            {f"{prefix}/{MANIFEST}": body}, f"{prefix}: complete", self._head
        )
        revision = self._head
        self._verify_remote(prefix, manifest, revision)
        self._prune()
        return revision

    def _existing_manifest(self, prefix: str) -> dict[str, Any] | None:
        path = f"{prefix}/{MANIFEST}"
        if path not in self._store.list_files(prefix + "/"):
            return None
        return json.loads(self._store.read_bytes(path))

    def _is_intact(self, prefix: str, manifest: Mapping[str, Any]) -> bool:
        head = self._store.head()
        assert head is not None
        try:
            self._verify_remote(prefix, manifest, head)
        except CorruptCheckpointError:
            return False
        return True

    def _acknowledge(self, saved: dict[str, Any], new: dict[str, Any], prefix: str) -> str:
        head = self._store.head()
        same = (
            saved["files"] == new["files"]
            and saved["training_identity_sha256"] == new["training_identity_sha256"]
            and saved["next_input_offset"] == new["next_input_offset"]
        )
        if not same:
            changed = sorted(
                name
                for name in saved["files"].keys() | new["files"].keys()
                if saved["files"].get(name) != new["files"].get(name)
            )
            raise ConflictingCheckpointError(
                f"{prefix} was already written by attempt {saved['attempt_id']} and differs from "
                f"attempt {new['attempt_id']} in {changed or ['position or training identity']}"
            )
        if head != self._head:
            raise StaleWriterError(f"branch head is {head}, this writer expected {self._head}")
        assert head is not None
        return head

    def _verify_remote(self, prefix: str, manifest: Mapping[str, Any], revision: str) -> None:
        with tempfile.TemporaryDirectory(prefix="temper-verify-") as scratch:
            self._store.download(prefix + "/", Path(scratch), revision)
            verify_directory(Path(scratch) / prefix, manifest)

    def _prune(self) -> None:
        steps = complete_steps(self._store)
        expired = steps[: -self._keep]
        if not expired:
            return
        doomed = [p for step in expired for p in self._store.list_files(step_dir(step) + "/")]
        self._head = self._store.commit(
            {}, f"retention: drop steps {expired}", self._head, delete=doomed
        )

    def is_selected(self, milestone: str) -> bool:
        path = f"selected/{milestone}/{MANIFEST}"
        return path in self._store.list_files(f"selected/{milestone}/")

    def select(self, milestone: str, step: int, revision: str) -> str:
        """Pin a checkpoint for evaluation. The pin names a revision, never a live directory."""
        body = json.dumps(
            {"milestone": milestone, "global_step": step, "revision": revision}, sort_keys=True
        ).encode("utf-8")
        self._store.pin(f"selected-{milestone}-{revision[:12]}", revision)
        self._head = self._store.commit(
            {f"selected/{milestone}/{MANIFEST}": body}, f"select {milestone}", self._head
        )
        return revision


def complete_steps(store: CheckpointStore, revision: str | None = None) -> list[int]:
    matches = (_STEP.match(path) for path in store.list_files("checkpoints/", revision))
    return sorted(int(match.group(1)) for match in matches if match)


def restore_latest(
    store: CheckpointStore, destination: Path, identity: Mapping[str, Any]
) -> Restored | None:
    """Download the newest checkpoint that passes verification.

    Returns None only when no attempt ever began training. Otherwise a run without a usable
    checkpoint raises, so a retry never silently begins again from step zero.
    """
    revision = store.head()
    if revision is None:
        return None
    rejected: dict[int, str] = {}
    for step in reversed(complete_steps(store, revision)):
        prefix = step_dir(step)
        manifest = json.loads(store.read_bytes(f"{prefix}/{MANIFEST}", revision))
        require_compatible(manifest["training_identity"], identity)
        target = destination / prefix
        shutil.rmtree(target, ignore_errors=True)
        store.download(prefix + "/", destination, revision)
        try:
            verify_directory(target, manifest)
        except CorruptCheckpointError as error:
            rejected[step] = str(error)
            shutil.rmtree(target, ignore_errors=True)
            continue
        return Restored(target, manifest, revision, rejected)
    begun = _begun_attempts(store, revision)
    if rejected or begun:
        raise NoRecoveryPointError(
            f"attempts {begun} began training but no checkpoint can be restored; "
            f"rejected steps: {rejected or 'none'}"
        )
    return None


def _begun_attempts(store: CheckpointStore, revision: str) -> list[str]:
    paths = store.list_files("attempts/", revision)
    return sorted(path.split("/")[1] for path in paths if path.endswith(f"/{BEGUN}"))
