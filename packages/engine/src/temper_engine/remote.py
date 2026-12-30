"""Branch-scoped file stores with optimistic concurrency.

A store holds one branch, for example one per training run. Every commit names the head it was built
on, and a commit built on an older head is refused. The Hub enforces this through ``parent_commit``.
The local store enforces it with a lock file so the same tests cover both.
"""

import fcntl
import json
import shutil
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, Protocol

from temper_sandbox.core.hashing import stable_hash

TRIES = 6  # with the pauses between them, half a minute
_TRANSIENT = frozenset({408, 425, 429, 500, 502, 503, 504})


class StaleWriterError(RuntimeError):
    """The branch moved since this writer last read it."""


class StoreError(RuntimeError):
    """The store could not complete an operation."""


class BranchStore(Protocol):
    def head(self) -> str | None:
        """Current revision of the branch, or None when it does not exist."""
        ...

    def list_files(self, prefix: str = "", revision: str | None = None) -> list[str]: ...

    def commit(
        self,
        add: Mapping[str, Path | bytes],
        message: str,
        parent: str | None,
        delete: Sequence[str] = (),
    ) -> str: ...

    def download(self, prefix: str, destination: Path, revision: str | None = None) -> None:
        """Copy every file below prefix into destination, keeping relative paths."""
        ...

    def read_bytes(self, path: str, revision: str | None = None) -> bytes: ...

    def pin(self, name: str, revision: str) -> str:
        """Give a revision a permanent name that rolling retention cannot remove."""
        ...

    def pinned(self, name: str) -> str | None:
        """The revision that a name stands for, or None. Tells a retry what already happened."""
        ...


class LocalStore:
    """Directory-backed store. Each revision is a manifest over content-addressed blobs."""

    def __init__(self, root: Path, name: str) -> None:
        self._root = Path(root) / name
        self._blobs = self._root / "blobs"
        self._revisions = self._root / "revisions"
        self._pins = self._root / "pins"

    @contextmanager
    def _lock(self) -> Iterator[None]:
        self._root.mkdir(parents=True, exist_ok=True)
        with open(self._root / "lock", "w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def head(self) -> str | None:
        pointer = self._root / "HEAD"
        return pointer.read_text("utf-8").strip() if pointer.exists() else None

    def _tree(self, revision: str | None) -> dict[str, str]:
        revision = revision or self.head()
        if revision is None:
            return {}
        pin = self._pins / revision.replace("/", "__")
        if pin.exists():  # on the Hub a tag can be used wherever a commit can
            revision = pin.read_text("utf-8")
        path = self._revisions / f"{revision}.json"
        if not path.exists():
            raise StoreError(f"unknown revision {revision}")
        return json.loads(path.read_text("utf-8"))["tree"]

    def list_files(self, prefix: str = "", revision: str | None = None) -> list[str]:
        return sorted(path for path in self._tree(revision) if path.startswith(prefix))

    def _put_blob(self, content: Path | bytes) -> str:
        import hashlib

        self._blobs.mkdir(parents=True, exist_ok=True)
        data = content if isinstance(content, bytes) else Path(content).read_bytes()
        name = hashlib.sha256(data).hexdigest()
        target = self._blobs / name
        if not target.exists():
            partial = self._blobs / f".{name}.partial"  # commit holds the lock
            partial.write_bytes(data)
            partial.replace(target)
        return name

    def commit(
        self,
        add: Mapping[str, Path | bytes],
        message: str,
        parent: str | None,
        delete: Sequence[str] = (),
    ) -> str:
        with self._lock():
            head = self.head()
            if head != parent:
                raise StaleWriterError(f"branch head is {head}, this writer expected {parent}")
            tree = dict(self._tree(head))
            for path in delete:
                tree.pop(path, None)
            for path, content in add.items():
                tree[path] = self._put_blob(content)
            record = {"parent": head, "message": message, "tree": tree}
            revision = stable_hash(record)[:40]  # as long as a commit on the Hub
            self._revisions.mkdir(parents=True, exist_ok=True)
            (self._revisions / f"{revision}.json").write_text(json.dumps(record), "utf-8")
            pointer = self._root / f".HEAD.{revision}"
            pointer.write_text(revision, "utf-8")
            pointer.replace(self._root / "HEAD")
            return revision

    def download(self, prefix: str, destination: Path, revision: str | None = None) -> None:
        tree = self._tree(revision)
        for path, blob in tree.items():
            if path.startswith(prefix):
                target = Path(destination) / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self._blobs / blob, target)

    def read_bytes(self, path: str, revision: str | None = None) -> bytes:
        tree = self._tree(revision)
        if path not in tree:
            raise StoreError(f"{path} does not exist at {revision or 'head'}")
        return (self._blobs / tree[path]).read_bytes()

    def pin(self, name: str, revision: str) -> str:
        self._tree(revision)
        self._pins.mkdir(parents=True, exist_ok=True)
        target = self._pins / name.replace("/", "__")
        if target.exists() and target.read_text("utf-8") != revision:
            raise StoreError(f"pin {name} already names {target.read_text('utf-8')}")
        target.write_text(revision, "utf-8")
        return revision

    def pinned(self, name: str) -> str | None:
        target = self._pins / name.replace("/", "__")
        return target.read_text("utf-8") if target.exists() else None


class HubStore:
    """One branch of a private Hub repository.

    A short failure of the Hub must not end a paid run, so every request is repeated. A write whose
    reply was lost may have happened. It is looked up before it is sent again.
    """

    def __init__(
        self,
        repo_id: str,
        branch: str,
        api: Any | None = None,
        repo_type: Literal["model", "dataset"] = "model",
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi()
        self._api = api
        self._repo = repo_id
        self._branch = branch
        self._type = repo_type
        self._sleep = sleep

    def _repeated(self, request: Callable[[], Any]) -> Any:
        """For requests that may be sent twice without harm."""
        for attempt in range(TRIES - 1):
            try:
                return request()
            except Exception as error:
                if not _transient(error):
                    raise
                self._sleep(2.0**attempt)
        return request()

    def _create(self, request: Callable[[], Any], exists: Callable[[], bool]) -> None:
        """Create a named thing once. A conflict after a lost reply may be our own first request."""
        unclear = False

        def once() -> None:
            nonlocal unclear
            try:
                request()
            except Exception as error:
                if unclear and _status(error) == 409 and exists():
                    return
                unclear = unclear or _transient(error)
                raise

        self._repeated(once)

    def require_private(self) -> None:
        """Raw rows, reviews and checkpoints never go to a repository that others can read."""
        info = self._repeated(lambda: self._api.repo_info(repo_id=self._repo, repo_type=self._type))
        if not info.private:
            raise StoreError(f"{self._repo} is public; make it private before uploading")

    def _refs(self) -> Any:
        return self._repeated(
            lambda: self._api.list_repo_refs(repo_id=self._repo, repo_type=self._type)
        )

    def head(self) -> str | None:
        for ref in self._refs().branches:
            if ref.name == self._branch:
                return ref.target_commit
        return None

    def _ensure_branch(self) -> str:
        """Create the branch from the repository's first commit so it starts without run files."""
        commits = self._repeated(
            lambda: self._api.list_repo_commits(repo_id=self._repo, repo_type=self._type)
        )
        root = commits[-1].commit_id
        self._create(
            lambda: self._api.create_branch(
                repo_id=self._repo,
                branch=self._branch,
                revision=root,
                repo_type=self._type,
                exist_ok=False,
            ),
            exists=lambda: self.head() == root,
        )
        head = self.head()
        if head is None:
            raise StoreError(f"{self._branch} is missing right after it was created")
        if head != root:
            raise StaleWriterError(f"another writer already uses {self._branch}")
        return head

    def list_files(self, prefix: str = "", revision: str | None = None) -> list[str]:
        revision = revision or self.head()
        if revision is None:
            return []
        entries = self._repeated(
            lambda: list(
                self._api.list_repo_tree(
                    repo_id=self._repo, recursive=True, revision=revision, repo_type=self._type
                )
            )
        )
        # Folders have no size attribute. Only files can be restored.
        return sorted(e.path for e in entries if hasattr(e, "size") and e.path.startswith(prefix))

    def commit(
        self,
        add: Mapping[str, Path | bytes],
        message: str,
        parent: str | None,
        delete: Sequence[str] = (),
    ) -> str:
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete
        from huggingface_hub.errors import HfHubHTTPError

        if parent is None:
            if self.head() is not None:
                raise StaleWriterError(f"{self._branch} already exists")
            try:
                parent = self._ensure_branch()
            except HfHubHTTPError as error:
                if _status(error) == 409:
                    raise StaleWriterError(f"{self._branch} was created concurrently") from error
                raise
        operations: list[Any] = [
            CommitOperationAdd(path_in_repo=path, path_or_fileobj=content)
            for path, content in sorted(add.items())
        ]
        # Written into the commit, so that it can be recognised when only its reply is lost.
        contents = {o.path_in_repo: o.upload_info.sha256.hex() for o in operations}
        operations += [CommitOperationDelete(path_in_repo=path) for path in sorted(delete)]
        mark = stable_hash([parent, message, contents, sorted(delete)])
        unclear = False
        for attempt in range(TRIES):
            if attempt:
                self._sleep(2.0 ** (attempt - 1))
                if landed := self._landed(mark):
                    return landed
            try:
                return self._api.create_commit(
                    repo_id=self._repo,
                    operations=operations,
                    commit_message=message,
                    commit_description=mark,
                    repo_type=self._type,
                    revision=self._branch,
                    parent_commit=parent,
                ).oid
            except Exception as error:
                if _status(error) in (409, 412):
                    if unclear and (landed := self._landed(mark)):
                        return landed
                    raise StaleWriterError(f"{self._branch} moved past {parent}") from error
                if not _transient(error) or attempt == TRIES - 1:
                    raise
                unclear = True
        raise AssertionError("unreachable")

    def _landed(self, mark: str) -> str | None:
        """The newest commit, if it is the one with this mark."""
        commits = self._repeated(
            lambda: self._api.list_repo_commits(
                repo_id=self._repo, repo_type=self._type, revision=self._branch
            )
        )
        return commits[0].commit_id if mark in (commits[0].message or "") else None

    def download(self, prefix: str, destination: Path, revision: str | None = None) -> None:
        revision = revision or self.head()
        self._repeated(
            lambda: self._api.snapshot_download(
                repo_id=self._repo,
                repo_type=self._type,
                revision=revision,
                local_dir=str(destination),
                allow_patterns=[f"{prefix}*"],
            )
        )

    def read_bytes(self, path: str, revision: str | None = None) -> bytes:
        from huggingface_hub.errors import EntryNotFoundError

        pinned = revision or self.head()
        try:
            local = self._repeated(
                lambda: self._api.hf_hub_download(
                    repo_id=self._repo, filename=path, repo_type=self._type, revision=pinned
                )
            )
        except EntryNotFoundError as error:
            raise StoreError(f"{path} does not exist at {revision or 'head'}") from error
        return Path(local).read_bytes()

    def pin(self, name: str, revision: str) -> str:
        self._create(
            lambda: self._api.create_tag(
                repo_id=self._repo,
                tag=name,
                revision=revision,
                repo_type=self._type,
                exist_ok=False,
            ),
            exists=lambda: self.pinned(name) == revision,
        )
        return revision

    def pinned(self, name: str) -> str | None:
        return next((tag.target_commit for tag in self._refs().tags if tag.name == name), None)


def _transient(error: Exception) -> bool:
    """Whether the same request may well succeed in a moment."""
    from huggingface_hub.errors import LocalEntryNotFoundError

    # The Hub client reports a download without a connection as a file that is not in its cache.
    if isinstance(error, ConnectionError | TimeoutError | LocalEntryNotFoundError):
        return True
    # Some versions of the client use httpx and others httpx2. Their errors only share the name.
    if any(kind.__name__ == "TransportError" for kind in type(error).__mro__):
        return True
    return _status(error) in _TRANSIENT


def _status(error: Any) -> int | None:
    return getattr(getattr(error, "response", None), "status_code", None)
