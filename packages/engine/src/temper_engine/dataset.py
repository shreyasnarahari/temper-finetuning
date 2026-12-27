"""Shards and manifests: how a dataset directory describes itself."""

import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import Field
from temper_sandbox.core.hashing import canonical_json
from temper_sandbox.core.records import Record
from temper_sandbox.core.storage import AttemptEnvelope, read_parquet, write_parquet

from .derived import PairRow, PromptRow
from .importers.base import ImportedPreference, ImportEnvelope

MANIFEST = "manifest.json"
ROWS_PER_PART = 2000

# pairs and grpo_prompts belong to the versions that M5 and M6 derive from this one.
Kind = Literal["traj", "failures", "imports", "import_pairs", "pairs", "grpo_prompts"]
RECORDS: dict[str, type[Record]] = {
    "traj": AttemptEnvelope,
    "failures": AttemptEnvelope,
    "imports": ImportEnvelope,
    "import_pairs": ImportedPreference,
    "pairs": PairRow,
    "grpo_prompts": PromptRow,
}


class FileEntry(Record):
    path: str
    kind: Kind
    split: Literal["train"] = "train"
    verification_scope: Literal["sandbox", "structural"]
    source: str
    license: str
    schema_version: int = 1
    rows: int = Field(ge=1)
    ids_sha256: str  # over the IDs in file order
    sha256: str
    bytes: int
    public: bool  # failures and reviews never leave the private repository


def file_sha256(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def ids_sha256(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def row_id(record: Any) -> str:
    if isinstance(record, AttemptEnvelope):
        assert record.trajectory is not None
        return record.trajectory.traj_id
    if isinstance(record, PairRow):
        return record.pair.pair_id
    if isinstance(record, PromptRow):
        return record.prompt_id
    return record.example_id


def write_shards(
    records: Sequence[Record],
    root: Path,
    kind: Kind,
    *,
    source: str,
    license: str,
    folder: str = "",
    public: bool = True,
    structural: bool | None = None,
    rows_per_part: int = ROWS_PER_PART,
) -> list[FileEntry]:
    """Write `<kind>/[<folder>/]train/part-00000.parquet` and further parts.

    `structural` says that no sandbox verified these rows. Imports always are.
    """
    if structural is None:
        structural = kind.startswith("import")
    directory = root / kind / folder / "train"
    directory.mkdir(parents=True, exist_ok=True)
    entries = []
    for number, start in enumerate(range(0, len(records), rows_per_part)):
        part = records[start : start + rows_per_part]
        path = directory / f"part-{number:05d}.parquet"
        write_parquet(path, part)
        entries.append(
            FileEntry(
                path=path.relative_to(root).as_posix(),
                kind=kind,
                verification_scope="structural" if structural else "sandbox",
                source=source,
                license=license,
                rows=len(part),
                ids_sha256=ids_sha256([row_id(record) for record in part]),
                sha256=file_sha256(path),
                bytes=path.stat().st_size,
                public=public,
            )
        )
    return entries


def read_shard(root: Path, entry: FileEntry) -> list[Any]:
    return read_parquet(root / entry.path, RECORDS[entry.kind])


def write_manifest(root: Path, manifest: dict[str, Any]) -> None:
    text = json.dumps(json.loads(canonical_json(manifest)), indent=2, ensure_ascii=False)
    (root / MANIFEST).write_text(text + "\n", "utf-8")


def read_manifest(root: Path) -> dict[str, Any]:
    return json.loads((root / MANIFEST).read_text("utf-8"))


def file_problems(
    root: Path,
    manifest: dict[str, Any],
    inspect: Callable[[FileEntry, list[Any]], list[str]] = lambda entry, records: [],
    ignore: Sequence[str] = (),
) -> list[str]:
    """Compare every file with the manifest, then hand its rows to a caller's own checks."""
    entries = [FileEntry.model_validate(entry) for entry in manifest["files"]]
    listed = {entry.path for entry in entries} | {MANIFEST, *ignore}
    found = [
        f"{path.relative_to(root).as_posix()} is not in the manifest"
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.relative_to(root).as_posix() not in listed
    ]
    for entry in entries:
        path = root / entry.path
        if not path.exists():
            found.append(f"{entry.path} is missing")
            continue
        if file_sha256(path) != entry.sha256:
            found.append(f"{entry.path} does not match its checksum")
            continue
        records = read_shard(root, entry)
        ids = [row_id(record) for record in records]
        if len(records) != entry.rows or ids_sha256(ids) != entry.ids_sha256:
            found.append(f"{entry.path} does not hold the rows that the manifest lists")
        found += inspect(entry, records)
    return found
