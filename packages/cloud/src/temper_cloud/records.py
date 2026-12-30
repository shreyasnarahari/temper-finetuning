"""Durable attempt records, stored beside the run's checkpoints.

The entrypoint writes only before the workload starts and after it has exited, so it never races
the trainer for the branch head.
"""

import json
import shutil
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

Content = Path | bytes


class RecordStore(Protocol):
    def segments(self, attempt_id: str) -> dict[str, dict[str, Any]]:
        """Earlier container runs of one attempt, as {segment: {file name: document}}."""
        ...

    def put(self, segment: str, files: Mapping[str, Content]) -> None: ...


def encode(document: Any) -> bytes:
    return (json.dumps(document, indent=2, sort_keys=True) + "\n").encode("utf-8")


def segment_name(attempt_id: str, index: int) -> str:
    return attempt_id if index == 0 else f"{attempt_id}-r{index}"


def _belongs(segment: str, attempt_id: str) -> bool:
    suffix = segment.removeprefix(attempt_id)
    return segment.startswith(attempt_id) and (
        suffix == "" or (suffix.startswith("-r") and suffix[2:].isdigit())
    )


_DOCUMENTS = ("started.json", "run.json")


class LocalRecords:
    def __init__(self, root: Path, run_id: str) -> None:
        self._root = root / run_id / "attempts"

    def segments(self, attempt_id: str) -> dict[str, dict[str, Any]]:
        if not self._root.exists():
            return {}
        return {
            path.name: {
                name: json.loads((path / name).read_text("utf-8"))
                for name in _DOCUMENTS
                if (path / name).exists()
            }
            for path in sorted(self._root.iterdir())
            if _belongs(path.name, attempt_id)
        }

    def put(self, segment: str, files: Mapping[str, Content]) -> None:
        for name, content in files.items():
            target = self._root / segment / name
            if target.exists():
                raise FileExistsError(f"attempt record {segment}/{name} is immutable")
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                target.write_bytes(content)
            else:
                shutil.copyfile(content, target)


class HubRecords:
    def __init__(
        self,
        repo_id: str,
        run_id: str,
        api: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi()
        self._api = api
        self._repo = repo_id
        self._branch = f"run/{run_id}"
        self._sleep = sleep

    def _repeated(self, action: Callable[[], Any]) -> Any:
        """Three tries, because one bad moment of the Hub should not cost a job its record."""
        for attempt in range(2):
            try:
                return action()
            except Exception:
                self._sleep(2.0**attempt)
        return action()

    def require_private(self) -> None:
        """Records hold logs, prompts and completions, so nobody else may read them."""
        info = self._repeated(lambda: self._api.repo_info(repo_id=self._repo, repo_type="model"))
        if not info.private:
            raise RuntimeError(f"{self._repo} is public; make it private before a job starts")

    def _exists(self) -> bool:
        refs = self._api.list_repo_refs(repo_id=self._repo, repo_type="model")
        return any(ref.name == self._branch for ref in refs.branches)

    def _files(self) -> list[str]:
        entries = self._api.list_repo_tree(
            repo_id=self._repo, recursive=True, revision=self._branch, repo_type="model"
        )
        return [entry.path for entry in entries if hasattr(entry, "size")]

    def segments(self, attempt_id: str) -> dict[str, dict[str, Any]]:
        return self._repeated(lambda: self._read_segments(attempt_id))

    def _read_segments(self, attempt_id: str) -> dict[str, dict[str, Any]]:
        if not self._exists():
            return {}
        found: dict[str, dict[str, Any]] = {}
        for path in self._files():
            parts = path.split("/")
            if len(parts) != 3 or parts[0] != "attempts" or not _belongs(parts[1], attempt_id):
                continue
            documents = found.setdefault(parts[1], {})
            if parts[2] in _DOCUMENTS:
                local = self._api.hf_hub_download(
                    repo_id=self._repo, filename=path, repo_type="model", revision=self._branch
                )
                documents[parts[2]] = json.loads(Path(local).read_text("utf-8"))
        return found

    def put(self, segment: str, files: Mapping[str, Content]) -> None:
        from huggingface_hub import CommitOperationAdd

        if self._exists():
            present = set(self._files())
            for name in files:
                path = f"attempts/{segment}/{name}"
                if path in present:
                    raise FileExistsError(f"attempt record {segment}/{name} is immutable")
        operations = [
            CommitOperationAdd(path_in_repo=f"attempts/{segment}/{name}", path_or_fileobj=content)
            for name, content in sorted(files.items())
        ]

        def commit() -> None:
            if not self._exists():
                commits = self._api.list_repo_commits(repo_id=self._repo, repo_type="model")
                self._api.create_branch(
                    repo_id=self._repo,
                    branch=self._branch,
                    revision=commits[-1].commit_id,
                    repo_type="model",
                    exist_ok=True,
                )
            self._api.create_commit(
                repo_id=self._repo,
                operations=operations,
                commit_message=f"records for {segment}",
                repo_type="model",
                revision=self._branch,
            )

        self._repeated(commit)


def open_records(environment: Mapping[str, str], run_id: str) -> RecordStore:
    local = environment.get("TEMPER_RECORDS_DIR")
    if local:
        return LocalRecords(Path(local), run_id)
    repo = environment.get("TEMPER_CKPT_REPO")
    if not repo:
        raise RuntimeError("no durable store: set hub.checkpoints in configs/cloud.yaml")
    records = HubRecords(repo, run_id)
    records.require_private()
    return records
