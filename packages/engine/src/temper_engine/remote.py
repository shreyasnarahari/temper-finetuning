"""Branch-scoped file stores with optimistic concurrency.

A store holds one branch, for example one per training run. Every commit names the head it was built
on, and a commit built on an older head is refused. The Hub enforces this through ``parent_commit``.
The local store enforces it with a lock file so the same tests cover both.
"""

import fcntl
import json
import shutil
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, Protocol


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
            partial = self._blobs / f".{name}.{uuid.uuid4().hex}"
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
            revision = uuid.uuid4().hex
            self._revisions.mkdir(parents=True, exist_ok=True)
            record = {"parent": head, "message": message, "tree": tree}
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
    """One branch of a private Hub repository."""

    def __init__(
        self,
        repo_id: str,
        branch: str,
        api: Any | None = None,
        repo_type: Literal["model", "dataset"] = "model",
    ) -> None:
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi()
        self._api = api
        self._repo = repo_id
        self._branch = branch
        self._type = repo_type

    def require_private(self) -> None:
        """Raw rows, reviews and checkpoints never go to a repository that others can read."""
        if not self._api.repo_info(repo_id=self._repo, repo_type=self._type).private:
            raise StoreError(f"{self._repo} is public; make it private before uploading")

    def head(self) -> str | None:
        refs = self._api.list_repo_refs(repo_id=self._repo, repo_type=self._type)
        for ref in refs.branches:
            if ref.name == self._branch:
                return ref.target_commit
        return None

    def _ensure_branch(self) -> str:
        """Create the branch from the repository's first commit so it starts without run files."""
        commits = self._api.list_repo_commits(repo_id=self._repo, repo_type=self._type)
        self._api.create_branch(
            repo_id=self._repo,
            branch=self._branch,
            revision=commits[-1].commit_id,
            repo_type=self._type,
            exist_ok=False,
        )
        head = self.head()
        if head is None:
            raise StoreError(f"{self._branch} is missing right after it was created")
        return head

    def list_files(self, prefix: str = "", revision: str | None = None) -> list[str]:
        revision = revision or self.head()
        if revision is None:
            return []
        entries = self._api.list_repo_tree(
            repo_id=self._repo, recursive=True, revision=revision, repo_type=self._type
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
        operations += [CommitOperationDelete(path_in_repo=path) for path in sorted(delete)]
        try:
            info = self._api.create_commit(
                repo_id=self._repo,
                operations=operations,
                commit_message=message,
                repo_type=self._type,
                revision=self._branch,
                parent_commit=parent,
            )
        except HfHubHTTPError as error:
            if _status(error) in (409, 412):
                raise StaleWriterError(f"{self._branch} moved past {parent}") from error
            raise
        return info.oid

    def download(self, prefix: str, destination: Path, revision: str | None = None) -> None:
        self._api.snapshot_download(
            repo_id=self._repo,
            repo_type=self._type,
            revision=revision or self.head(),
            local_dir=str(destination),
            allow_patterns=[f"{prefix}*"],
        )

    def read_bytes(self, path: str, revision: str | None = None) -> bytes:
        from huggingface_hub.errors import EntryNotFoundError

        try:
            local = self._api.hf_hub_download(
                repo_id=self._repo,
                filename=path,
                repo_type=self._type,
                revision=revision or self.head(),
            )
        except EntryNotFoundError as error:
            raise StoreError(f"{path} does not exist at {revision or 'head'}") from error
        return Path(local).read_bytes()

    def pin(self, name: str, revision: str) -> str:
        self._api.create_tag(
            repo_id=self._repo, tag=name, revision=revision, repo_type=self._type, exist_ok=False
        )
        return revision

    def pinned(self, name: str) -> str | None:
        refs = self._api.list_repo_refs(repo_id=self._repo, repo_type=self._type)
        return next((tag.target_commit for tag in refs.tags if tag.name == name), None)


def _status(error: Any) -> int | None:
    return getattr(getattr(error, "response", None), "status_code", None)
