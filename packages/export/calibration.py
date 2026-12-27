"""Choose the training rows that AWQ calibrates on. Runs in the CPU environment.

    python packages/export/calibration.py --config configs/export/gemma4_e4b.yaml

The rows come from the SFT mixture, so they are training rows already. They are compared with the
evaluation index once more. The manifest holds row IDs and lengths, no text.
"""

import json
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import typer
from artifacts import BuildError, file_sha256
from settings import ExportConfig, load_config
from temper_engine.dataset import MANIFEST, ids_sha256
from temper_sandbox.core.hashing import stable_hash
from temper_sandbox.core.storage import AttemptEnvelope
from temper_sandbox.domains import HELDOUT_DOMAIN

# Filled in this order, scarce kinds first. A row that fits several kinds is used once.
QUOTAS = {
    "recovery": 16,
    "long": 16,
    "parallel": 24,
    "multi_step": 24,
    "no_call": 24,
    "single": 24,
}
SEED = 3407
LONG = 0.75  # of the token limit


@dataclass(frozen=True)
class Row:
    row_id: str
    source: str
    tokens: int
    kinds: frozenset[str]


def kinds_of(
    messages: Sequence[Any], tags: Iterable[str], tokens: int, limit: int
) -> frozenset[str]:
    turns = [len(message.tool_calls) for message in messages if message.tool_calls]
    found = {
        "recovery": "error_recovery" in set(tags),
        "long": tokens >= LONG * limit,
        "parallel": any(count > 1 for count in turns),
        "multi_step": len(turns) > 1,
        "no_call": not turns,
        "single": turns == [1],
    }
    return frozenset(name for name, holds in found.items() if holds)


def choose(rows: Iterable[Row], limit: int, seed: int = SEED) -> dict[str, list[Row]]:
    """The same rows for the same seed, whatever order they arrive in."""
    pool = [row for row in rows if row.tokens <= limit]
    pool.sort(key=lambda row: stable_hash([seed, row.row_id]))
    used: set[str] = set()
    chosen: dict[str, list[Row]] = {}
    for kind, places in QUOTAS.items():
        fitting = [row for row in pool if kind in row.kinds and row.row_id not in used][:places]
        if len(fitting) < places:
            raise BuildError(f"only {len(fitting)} of {places} rows are left for {kind}")
        chosen[kind] = fitting
        used |= {row.row_id for row in fitting}
    return chosen


def describe(chosen: dict[str, list[Row]], **facts: Any) -> dict[str, Any]:
    rows = [row for group in chosen.values() for row in group]
    lengths = [row.tokens for row in rows]
    return {
        **facts,
        "seed": SEED,
        "rows": len(rows),
        "ids_sha256": ids_sha256([row.row_id for row in rows]),
        "tokens": {"min": min(lengths), "median": median(lengths), "max": max(lengths)},
        "sources": dict(sorted(Counter(row.source for row in rows).items())),
        "chosen": {
            kind: [{"row_id": row.row_id, "tokens": row.tokens} for row in group]
            for kind, group in chosen.items()
        },
    }


def check_eligible(records: Iterable[Any], messages: Callable[[Any], Any], index: Any) -> None:
    from temper_sandbox.core.splits import require_trainable

    for record in records:
        if isinstance(record, AttemptEnvelope):
            require_trainable(record.task)
            if record.task.domain == HELDOUT_DOMAIN:
                raise BuildError(f"{record.task.task_id} belongs to the held-out domain")
        if hits := index.hits(messages(record)):
            raise BuildError(
                f"a calibration row overlaps with {hits[0].source} {hits[0].identifier}"
            )


def _family(config: ExportConfig) -> Any:
    from temper_train.data.families import load_specs, open_family

    return open_family(load_specs(config.families)[config.model])


def read_rows(config: ExportConfig, root: Path) -> list[list[int]]:
    """Token IDs of the pinned rows, rendered like training data."""
    from temper_train.cli import _fetch
    from temper_train.data.masking import build
    from temper_train.data.rows import conversation, load_records

    settings = config.calibration
    if settings.sha256 is None:
        raise BuildError(
            f"pin calibration.sha256 of {config.model} first; calibration.py prints it"
        )
    if (actual := file_sha256(root / settings.manifest)) != settings.sha256:
        raise BuildError(f"{settings.manifest} has digest {actual}, not the pinned one")
    manifest = json.loads((root / settings.manifest).read_text("utf-8"))
    for path in (settings.mixture, settings.parent):
        _fetch(root, path)
    if file_sha256(root / settings.mixture / MANIFEST) != manifest["mixture_sha256"]:
        raise BuildError(f"{settings.mixture} is not the mixture that the rows were chosen from")
    ids = [row["row_id"] for group in manifest["chosen"].values() for row in group]
    family = _family(config)
    records = load_records(root / settings.mixture, root / settings.parent, ids)
    return [build(family, *conversation(record)).input_ids for record in records]


def select(config: ExportConfig, root: Path) -> dict[str, Any]:
    from temper_engine.overlap import load_evaluation
    from temper_sandbox.core.identity import sandbox_hash
    from temper_train.data.rows import ROWS, conversation, load_records, read_subset

    settings, family = config.calibration, _family(config)
    index = load_evaluation(root, Path("configs/eval/suites.yaml"), sandbox_hash())
    mixture = root / settings.mixture
    ids, _ = read_subset(mixture, "all")
    lines = (mixture / ROWS).read_text("utf-8").splitlines()
    facts = {row["row_id"]: row for row in map(json.loads, lines)}
    records = dict(zip(ids, load_records(mixture, root / settings.parent, ids), strict=True))
    vocabulary = family.digests["vocabulary"]
    rows = [
        Row(name, facts[name]["source"], tokens, kinds)
        for name, record in records.items()
        if (tokens := facts[name]["tokens"].get(vocabulary)) is not None
        for kinds in [
            kinds_of(conversation(record)[0], facts[name]["observed_tags"], tokens, settings.tokens)
        ]
    ]
    chosen = choose(rows, settings.tokens)
    picked = [records[row.row_id] for group in chosen.values() for row in group]
    check_eligible(picked, lambda record: conversation(record)[0], index)
    return describe(
        chosen,
        model=config.model,
        mixture=settings.mixture.as_posix(),
        mixture_sha256=file_sha256(mixture / MANIFEST),
        tokenizer=family.digests,
        evaluation_index=index.digest,
        limit=settings.tokens,
    )


def main(config: Path = typer.Option(..., "--config")) -> None:
    """Choose 128 calibration rows and print the checksum to pin."""
    settings, root = load_config(config), Path.cwd()
    try:
        document = select(settings, root)
    except (BuildError, FileNotFoundError, ValueError, RuntimeError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from None
    target = root / settings.calibration.manifest
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(document, indent=2) + "\n", "utf-8")
    typer.echo(json.dumps({"manifest": str(target), "sha256": file_sha256(target)}))


if __name__ == "__main__":
    typer.run(main)
