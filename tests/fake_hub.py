"""An in-memory Hub repository.

Every call is bound against the signature of the installed HfApi, so an argument that this
huggingface-hub release does not accept fails here instead of on a rented GPU.
"""

import inspect
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import httpx
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from huggingface_hub.errors import HfHubHTTPError, RemoteEntryNotFoundError


def _error(kind, status: int, message: str):
    request = httpx.Request("POST", "https://huggingface.co/api/fake")
    return kind(message, response=httpx.Response(status, request=request))


def http_error(status: int) -> Exception:
    return _error(HfHubHTTPError, status, f"HTTP {status}")


@dataclass
class Commit:
    oid: str
    tree: dict[str, bytes]
    message: str
    description: str = ""
    parent: str | None = None


class FakeHub:
    def __init__(self) -> None:
        self.commits = {"c0": Commit("c0", {".gitattributes": b""}, "initial commit")}
        self.branches = {"main": "c0"}
        self.tags: dict[str, str] = {}
        self.fail_commits: list[Exception] = []
        # Per method: errors to raise, and whether the request has taken effect by then.
        self.faults: dict[str, list[tuple[Exception, bool]]] = {}
        self.private = True
        self._scratch = Path(tempfile.mkdtemp(prefix="fake-hub-"))

    def __getattribute__(self, name):
        value = object.__getattribute__(self, name)
        real = getattr(HfApi, name, None) if not name.startswith("_") else None
        if not callable(value) or real is None:
            return value

        def checked(**arguments):
            inspect.signature(real).bind(None, **arguments)
            faults = self.faults.get(name)
            if not faults:
                return value(**arguments)
            error, done = faults.pop(0)
            if done:
                value(**arguments)
            raise error

        return checked

    def _tree(self, revision: str) -> dict[str, bytes]:
        oid = self.branches.get(revision) or self.tags.get(revision) or revision
        return self.commits[oid].tree

    def repo_info(self, repo_id, repo_type):
        return SimpleNamespace(private=self.private)

    def list_repo_refs(self, repo_id, repo_type):
        branches = [SimpleNamespace(name=n, target_commit=c) for n, c in self.branches.items()]
        tags = [SimpleNamespace(name=n, target_commit=c) for n, c in self.tags.items()]
        return SimpleNamespace(branches=branches, tags=tags)

    def list_repo_commits(self, repo_id, repo_type, revision="main"):
        found, oid = [], self.branches[revision]
        while oid is not None:
            commit = self.commits[oid]
            row = {"commit_id": oid, "title": commit.message, "message": commit.description}
            found.append(SimpleNamespace(**row))
            oid = commit.parent
        return found

    def create_branch(self, repo_id, branch, revision, repo_type, exist_ok):
        if branch in self.branches:
            if exist_ok:
                return
            raise _error(HfHubHTTPError, 409, "reference already exists")
        self.branches[branch] = revision

    def list_repo_tree(self, repo_id, recursive, revision, repo_type):
        tree = self._tree(revision)
        folders = {str(parent) for path in tree for parent in Path(path).parents} - {"."}
        yield from (SimpleNamespace(path=folder) for folder in sorted(folders))
        yield from (SimpleNamespace(path=path, size=len(data)) for path, data in tree.items())

    def create_commit(
        self,
        repo_id,
        operations,
        commit_message,
        repo_type,
        revision,
        parent_commit=None,
        commit_description="",
    ):
        if self.fail_commits:
            raise self.fail_commits.pop(0)
        head = self.branches[revision]
        if parent_commit is not None and parent_commit != head:
            raise _error(HfHubHTTPError, 412, "a commit has happened since")
        tree = dict(self.commits[head].tree)
        for operation in operations:
            if isinstance(operation, CommitOperationDelete):
                del tree[operation.path_in_repo]
            else:
                assert isinstance(operation, CommitOperationAdd)
                source = operation.path_or_fileobj
                data = source if isinstance(source, bytes) else Path(source).read_bytes()
                tree[operation.path_in_repo] = data
        oid = f"c{len(self.commits)}"
        self.commits[oid] = Commit(oid, tree, commit_message, commit_description, head)
        self.branches[revision] = oid
        return SimpleNamespace(oid=oid)

    def snapshot_download(self, repo_id, repo_type, revision, local_dir, allow_patterns):
        (pattern,) = allow_patterns
        for path, data in self._tree(revision).items():
            if path.startswith(pattern.removesuffix("*")):
                target = Path(local_dir) / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        return local_dir

    def hf_hub_download(self, repo_id, filename, repo_type, revision):
        tree = self._tree(revision)
        if filename not in tree:
            raise _error(RemoteEntryNotFoundError, 404, filename)
        target = self._scratch / f"{len(list(self._scratch.iterdir()))}"
        target.write_bytes(tree[filename])
        return str(target)

    def create_tag(self, repo_id, tag, revision, repo_type, exist_ok):
        if tag in self.tags:
            raise _error(HfHubHTTPError, 409, "tag exists")
        self.tags[tag] = revision
