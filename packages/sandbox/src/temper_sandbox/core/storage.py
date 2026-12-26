"""Versioned storage envelopes, with JSON Lines and Parquet round trips."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from .hashing import canonical_json
from .records import SCHEMA_VERSION, PreferencePair, Record, Task, Termination, Trajectory


class AttemptEnvelope(Record):
    """One attempt at a task. An incomplete attempt has no trajectory and must be retried."""

    schema_version: Literal[1] = SCHEMA_VERSION
    status: Literal["scored", "incomplete"]
    task: Task
    model_id: str
    sample_index: int = Field(ge=0)
    termination: Termination | None = None
    trajectory: Trajectory | None = None
    initial_snapshot_hash: str
    final_snapshot_hash: str | None = None
    raw_turns: list[str] = Field(default_factory=list)
    parse_errors: list[str] = Field(default_factory=list)
    failure: str | None = None

    @model_validator(mode="after")
    def _status_matches_content(self) -> "AttemptEnvelope":
        scored = (self.trajectory, self.termination, self.final_snapshot_hash)
        if self.status == "scored" and None in scored:
            raise ValueError("a scored attempt needs a trajectory, termination and final hash")
        if self.status == "incomplete" and (self.trajectory is not None or not self.failure):
            raise ValueError("an incomplete attempt has a failure and no trajectory")
        return self


class PairEnvelope(Record):
    schema_version: Literal[1] = SCHEMA_VERSION
    pair: PreferencePair
    license: str
    parent_ids: list[str] = Field(min_length=1)


Envelope = AttemptEnvelope | PairEnvelope


def dump_line(record: Record) -> str:
    return canonical_json(record.model_dump(mode="json"))


def write_jsonl(path: Path, records: Iterable[Record]) -> None:
    path.write_text("".join(dump_line(record) + "\n" for record in records), "utf-8")


def read_jsonl[R: Record](path: Path, kind: type[R]) -> list[R]:
    lines = path.read_text("utf-8").splitlines()
    return [kind.model_validate_json(line) for line in lines if line]


def write_parquet(path: Path, records: Iterable[Record]) -> None:
    """Nested values are stored as canonical JSON text.

    Arrow would merge the argument keys of different tools into one struct and fill the gaps with
    nulls, so a missing argument could no longer be told apart from an explicit null.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [record.model_dump(mode="json") for record in records]
    columns: dict[str, list[Any]] = {}
    for row in rows:
        for key, value in row.items():
            nested = isinstance(value, dict | list)
            columns.setdefault(key, []).append(canonical_json(value) if nested else value)
    nested_columns = sorted(
        {key for row in rows for key, value in row.items() if isinstance(value, dict | list)}
    )
    table = pa.table(columns).replace_schema_metadata({"nested": json.dumps(nested_columns)})
    pq.write_table(table, path)


def read_parquet[R: Record](path: Path, kind: type[R]) -> list[R]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    nested = set(json.loads(table.schema.metadata[b"nested"]))
    records = []
    for row in table.to_pylist():
        decoded = {k: json.loads(v) if k in nested and v is not None else v for k, v in row.items()}
        records.append(kind.model_validate(decoded))
    return records
