"""Pins for the public benchmarks, and the instruction index that keeps them out of training.

    temper-eval pin-external --raw <directory with the downloaded files>

The raw files are not stored in the repository. Their digests, IDs and instructions are.
"""

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BFCL_CATEGORIES = {
    "simple_python": 400,
    "multiple": 200,
    "parallel": 200,
    "irrelevance": 240,
    "multi_turn_base": 200,
}


@dataclass(frozen=True)
class Benchmark:
    name: str
    source: str
    revision: str
    license: str
    scorer: str
    file: str  # path below the raw directory
    count: int
    note: str = ""


BENCHMARKS = [
    Benchmark(
        "when2call",
        "huggingface:nvidia/When2Call:test/when2call_test_mcq.jsonl",
        "0582f7749df63a96fdc3070932e83e72396ace53",
        "CC-BY-4.0",
        "multiple choice accuracy",
        "when2call/mcq.jsonl",
        3652,
        "The second test file needs an LLM judge, which this project does not use.",
    ),
    Benchmark(
        "ifeval",
        "huggingface:google/IFEval:ifeval_input_data.jsonl",
        "966cd89545d6b6acfd7638bc708b98261ca58e84",
        "Apache-2.0",
        "lm-eval==0.4.13 task ifeval, prompt_level_strict_acc",
        "ifeval/input.jsonl",
        541,
    ),
    *(
        Benchmark(
            f"bfcl_{category}",
            f"pypi:bfcl-eval:bfcl_eval/data/BFCL_v4_{category}.json",
            "2026.3.23",
            "Apache-2.0",
            "bfcl-eval==2026.3.23",
            f"bfcl/x/bfcl_eval/data/BFCL_v4_{category}.json",
            count,
        )
        for category, count in BFCL_CATEGORIES.items()
    ),
]


def _bfcl_text(row: dict[str, Any]) -> str:
    turns = (message for turn in row["question"] for message in turn)
    return "\n".join(m["content"] for m in turns if m["role"] == "user")


def instructions(name: str, lines: Iterable[str]) -> Iterator[tuple[str, str]]:
    """(ID, instruction) pairs of one benchmark file."""
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        if name == "when2call":
            yield row["uuid"], row["question"]
        elif name == "ifeval":
            yield str(row["key"]), row["prompt"]
        else:
            yield row["id"], _bfcl_text(row)


def _digest(values: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(values)).encode("utf-8")).hexdigest()


def pin(raw: Path) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Read the downloaded files and return the manifest and the instruction index."""
    manifest: dict[str, Any] = {}
    index: list[dict[str, str]] = []
    for benchmark in BENCHMARKS:
        data = (raw / benchmark.file).read_bytes()
        rows = list(instructions(benchmark.name, data.decode("utf-8").splitlines()))
        identifiers = [identifier for identifier, _ in rows]
        if len(rows) != benchmark.count or len(set(identifiers)) != len(rows):
            raise ValueError(
                f"{benchmark.name}: {len(rows)} rows and {len(set(identifiers))} IDs, "
                f"expected {benchmark.count}"
            )
        manifest[benchmark.name] = {
            "source": benchmark.source,
            "revision": benchmark.revision,
            "license": benchmark.license,
            "scorer": benchmark.scorer,
            "file_sha256": hashlib.sha256(data).hexdigest(),
            "count": len(rows),
            "ids_sha256": _digest(identifiers),
            **({"note": benchmark.note} if benchmark.note else {}),
        }
        index += [{"source": benchmark.name, "id": i, "text": text} for i, text in rows]
    return manifest, index


def ids(index: Path, source: str) -> set[str]:
    rows = (json.loads(line) for line in index.read_text("utf-8").splitlines())
    return {row["id"] for row in rows if row["source"] == source}


def write(raw: Path, directory: Path) -> None:
    manifest, index = pin(raw)
    directory.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    (directory / "external.json").write_text(text, "utf-8")
    lines = [json.dumps(row, sort_keys=True, ensure_ascii=False) for row in index]
    # json leaves U+2028 as is, and splitlines would break a row there.
    body = "\n".join(lines).replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    (directory / "instruction_index.jsonl").write_text(
        body.replace("\x85", "\\u0085") + "\n", "utf-8"
    )
