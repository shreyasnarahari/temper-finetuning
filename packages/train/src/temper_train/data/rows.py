"""Read the rows of a finished mixture. Works in the training image, which cannot build one."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from temper_engine.dataset import (
    MANIFEST,
    FileEntry,
    file_sha256,
    ids_sha256,
    read_manifest,
    read_shard,
    row_id,
)
from temper_sandbox.core.records import Message
from temper_sandbox.core.splits import require_trainable
from temper_sandbox.core.storage import AttemptEnvelope
from temper_sandbox.domains import load_domain

ROWS = "rows.jsonl"


class MixError(RuntimeError):
    """The mixture cannot be built or read as defined."""


def conversation(record: Any) -> tuple[list[Message], list[Any]]:
    """Messages and tool declarations of any training row."""
    if isinstance(record, AttemptEnvelope):
        assert record.trajectory is not None
        names = set(record.task.tool_names)
        tools = [spec for spec in load_domain(record.task.domain).tools() if spec.name in names]
        return record.trajectory.messages, tools
    return record.messages, record.tools


def read_subset(directory: Path, name: str) -> tuple[list[str], str]:
    """The ordered row IDs of one subset, checked against the manifest, and their digest."""
    manifest = read_manifest(directory)
    path = manifest["subsets"][name]["path"]
    if file_sha256(directory / path) != manifest["files"][path]:
        raise MixError(f"{directory / path} differs from its manifest")
    ids = (directory / path).read_text("utf-8").splitlines()
    digest = ids_sha256(ids)
    if digest != manifest["subsets"][name]["ids_sha256"] or len(set(ids)) != len(ids):
        raise MixError(f"{directory / path} does not hold the listed rows")
    return ids, digest


def load_records(directory: Path, parent: Path, ids: Sequence[str]) -> list[Any]:
    """The payloads of these rows, in this order, from the parent's immutable shards."""
    if file_sha256(parent / MANIFEST) != read_manifest(directory)["parent"]["manifest_sha256"]:
        raise MixError(f"{parent} is not the dataset that {directory} was built from")
    wanted = set(ids)
    shards = {
        row["shard"]
        for line in (directory / ROWS).read_text("utf-8").splitlines()
        if (row := json.loads(line))["row_id"] in wanted
    }
    found: dict[str, Any] = {}
    for entry in map(FileEntry.model_validate, read_manifest(parent)["files"]):
        if entry.path in shards:
            if file_sha256(parent / entry.path) != entry.sha256:
                raise MixError(f"{entry.path} does not match its checksum")
            found |= {row_id(r): r for r in read_shard(parent, entry) if row_id(r) in wanted}
    if missing := [name for name in ids if name not in found]:
        raise MixError(f"{len(missing)} rows are not in {parent}, for example {missing[0]}")
    records = [found[name] for name in ids]
    for record in records:
        if isinstance(record, AttemptEnvelope):
            require_trainable(record.task)
    return records
