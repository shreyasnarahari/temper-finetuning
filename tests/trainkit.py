"""Builders shared by the training data tests, and a full-size rehearsal of the mixture.

PYTHONPATH=tests python tests/trainkit.py rehearse docs/results/m4/mix-rehearsal.json
PYTHONPATH=tests python tests/trainkit.py render     # after a change to rendering or a pin
"""

import asyncio
import hashlib
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from temper_engine.dataset import FileEntry, read_manifest, write_manifest, write_shards
from temper_sandbox.core.episode import run_attempt
from temper_sandbox.core.scripted import ScriptedPolicy
from temper_sandbox.domains import TRAINING_DOMAINS, load_domain
from temper_train.data.families import TextFamily, load_specs, open_family
from tokenizers import AddedToken, Tokenizer
from tokenizers.decoders import ByteLevel as ByteDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ROOT / "configs" / "train" / "families.yaml"
TEMPLATES = ROOT / "tests" / "engine" / "templates"
FILES = {
    "gemma-4-31b": "gemma-4-31b-it",
    "gemma-4-e4b": "gemma-4-e4b-it",
    "ministral-3-14b": "ministral-3-14b-instruct-2512",
}
MARKERS = {
    "gemma-4": [
        *("<bos>", "<eos>", "<pad>", "<|turn>", "<turn|>", "<|tool>", "<tool|>", '<|"|>'),
        *("<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>"),
        *("<|channel>", "<channel|>", "<|think|>"),
    ],
    "ministral-3": [
        *("<s>", "</s>", "<pad>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"),
        *("[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_CALLS]", "[ARGS]"),
        *("[TOOL_RESULTS]", "[/TOOL_RESULTS]"),
    ],
}
# Downloaded by hand, never by a test. Tests that need the real files skip without them.
REAL = Path.home() / ".cache" / "temper" / "tokenizers"


def byte_tokenizer(markers: list[str]) -> Tokenizer:
    """One token per byte, plus the real control tokens. Small enough to build in a test."""
    alphabet = sorted(ByteLevel.alphabet())
    tokenizer = Tokenizer(BPE(vocab={letter: i for i, letter in enumerate(alphabet)}, merges=[]))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.decoder = ByteDecoder()
    tokenizer.add_special_tokens([AddedToken(m, special=True, normalized=False) for m in markers])
    return tokenizer


def write_toy_families(target: Path) -> tuple[Path, dict[str, Path]]:
    """The pinned templates and settings with a byte tokenizer. Returns the file and directories."""
    rows = yaml.safe_load(FAMILIES.read_text("utf-8"))
    places = {}
    for name, template in FILES.items():
        directory = target / name
        directory.mkdir(parents=True)
        shutil.copy(TEMPLATES / f"{template}.jinja", directory / "chat_template.jinja")
        markers = next(found for prefix, found in MARKERS.items() if name.startswith(prefix))
        byte_tokenizer(markers).save(str(directory / "tokenizer.json"))
        rows[name]["files"] = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.iterdir())
        }
        places[name] = directory
    path = target / "families.yaml"
    path.write_text(yaml.safe_dump({name: rows[name] for name in FILES}), "utf-8")
    return path, places


def toy_families(target: Path) -> dict[str, TextFamily]:
    path, places = write_toy_families(target)
    specs = load_specs(path)
    return {name: open_family(specs[name], directory) for name, directory in places.items()}


def real_family(name: str) -> TextFamily | None:
    directory = REAL / name
    return open_family(load_specs(FAMILIES)[name], directory) if directory.is_dir() else None


# A dataset version made of golden solutions


def _episode(domain: str, template: str, seed: int, wrong: bool = False) -> Any:
    loaded = load_domain(domain)
    compiled = loaded.compiled(template, seed)
    turns = compiled.wrong[0].turns if wrong else compiled.golden
    task = loaded.task(template, seed, "train")
    policy = ScriptedPolicy.of(loaded, turns)
    return asyncio.run(run_attempt(task, loaded, policy, model_id="scripted", source="teacher"))


def episodes(counts: dict[str, int], *, wrong: bool = False) -> list[Any]:
    """This many golden (or wrong) episodes per kind of template, spread over all domains."""
    found = []
    for kind, count in counts.items():
        templates = [
            (domain, name)
            for name_index in range(20)
            for domain in TRAINING_DOMAINS
            for index, (name, template) in enumerate(
                (n, t) for n, t in load_domain(domain).templates.items() if t.kind == kind
            )
            if index == name_index
        ]
        for index in range(count):
            domain, name = templates[index % len(templates)]
            seed = index // len(templates) + (500_000 if wrong else 0)
            found.append(_episode(domain, name, seed, wrong))
    return found


def write_parent(
    target: Path,
    good: list[Any],
    bad: list[Any] = (),  # type: ignore[assignment]
    imports: Path | None = None,
    imported: dict[str, list[Any]] | None = None,
    status: str = "candidate",
) -> Path:
    """The files that the mixture reads from a dataset version. Not a valid release."""
    files = write_shards(good, target, "traj", source="teacher", license="unlicensed-internal")
    if bad:
        files += write_shards(
            bad, target, "failures", source="teacher", license="unlicensed-internal", public=False
        )
    for source, rows in (imported or {}).items():
        files += write_shards(
            rows, target, "imports", source=source, license="CC-BY-4.0", folder=source
        )
    if imports is not None:
        for entry in map(FileEntry.model_validate, read_manifest(imports)["files"]):
            if entry.kind == "imports":
                copy = target / entry.path
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(imports / entry.path, copy)
                files.append(entry)
    write_manifest(
        target,
        {
            "version": "rehearsal",
            "status": status,
            "files": [entry.model_dump(mode="json") for entry in files],
        },
    )
    return target


# Recorded token IDs. The real tokenizers are too large for the repository, their output is not.

RENDERED = ROOT / "tests" / "train" / "fixtures" / "rendered.json"


def render_real(name: str) -> dict[str, Any]:
    from conversations import CASES, Tool
    from temper_engine.parsers import parse_reply
    from temper_train.data.masking import build

    family = real_family(name)
    assert family is not None, f"{REAL / name} is missing"
    cases = {}
    for case, messages in CASES.items():
        example = build(family, messages, [Tool])
        texts = [
            family.tokenizer.decode(example.input_ids[a:b], skip_special_tokens=False)
            for a, b in example.spans
        ]
        assert family.spec.parser is not None
        calls = [
            [[c.name, c.arguments] for c in parse_reply(family.spec.parser, text).tool_calls]
            for text in texts
        ]
        cases[case] = {
            "input_ids": example.input_ids,
            "spans": [list(span) for span in example.spans],
            "supervised_text": texts,
            "calls": calls,
        }
    return {"digests": family.digests, "cases": cases}


def record_rendered() -> None:
    document = {name: render_real(name) for name in FILES}
    RENDERED.write_text(json.dumps(document, ensure_ascii=False) + "\n", "utf-8")


# The rehearsal. Behavior counts come from docs/results/m2/rehearsal.json, which used the quotas of
# configs/engine/v0.1.yaml, and from the same campaign with larger shares for the scarce behaviors.

PLANNED = {
    "direct": 900,
    "clarify": 600,
    "recover": 600,
    "parallel": 1100,
    "multi": 1700,
    "single": 700,
    "distract": 400,
}
RAISED = {
    **PLANNED,
    "direct": 1380,
    "recover": 960,
    "single": 340,
    "distract": 200,
    "parallel": 820,
}


CAMPAIGNS = {"v0.1 as configured": PLANNED, "raised quotas": RAISED}


def rehearse(output: Path, processes: int = 7) -> None:
    """Measure the rows of both campaigns once, then choose from each campaign's own rows."""
    import tempfile

    from temper_engine.dataset import row_id
    from temper_engine.overlap import load_evaluation
    from temper_sandbox.core.identity import sandbox_hash
    from temper_train.data import mix

    base = mix.load_config(ROOT / "configs" / "train" / "sft-v1-noxlam.yaml")
    evaluation = load_evaluation(ROOT, base.evaluation, sandbox_hash())
    campaigns: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as scratch:
        started = time.perf_counter()
        by_kind = {
            kind: episodes({kind: max(counts[kind] for counts in CAMPAIGNS.values())})
            for kind in PLANNED
        }
        parent = write_parent(
            Path(scratch) / "parent",
            [row for rows in by_kind.values() for row in rows],
            episodes({"multi": 200, "recover": 100}, wrong=True),
            imports=ROOT / "data" / "imports-v1",
        )
        source = mix.Parent(version="rehearsal", path=parent, allow_candidate=True)
        config = base.model_copy(update={"parent": source})
        places = {name: REAL / name for name in config.measured}
        measured = mix.load_pool(config, ROOT, evaluation, places, processes)
        seconds = round(time.perf_counter() - started)
        for number, (label, counts) in enumerate(CAMPAIGNS.items()):
            own = {row_id(r) for kind, count in counts.items() for r in by_kind[kind][:count]}
            pool = [row for row in measured[0] if row.source != "temper" or row.row_id in own]
            entry: dict[str, Any] = {"kinds": counts, "eligible": mix.describe(pool)}
            try:
                built = mix.build_mixture(config, pool, *measured[1:])
            except mix.Shortage as shortage:
                entry["shortage"] = shortage.gaps or [str(shortage)]
            else:
                document = mix.write(built, Path(scratch) / f"mix-{number}")
                keys = ("reasons", "rebuilt_for_shorter_context", "replaced_no_call_rows")
                entry["mixture"] = {key: document[key] for key in (*keys, "subsets")}
            campaigns[label] = entry
            print(label, entry.get("shortage", "built"))
    report = {
        "what": "sft-v1-noxlam built from golden solutions of a scripted teacher and the real "
        "imports, with the real tokenizers. It shows which quotas can be met. It says nothing "
        "about a real teacher, and no row of it may be trained on.",
        "seconds": seconds,
        "excluded": Counter(reason.split(":")[0] for reason in measured[1].values()),
        "campaigns": campaigns,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", "utf-8")
    print(f"{seconds} s to make and measure the rows")


if __name__ == "__main__":
    if sys.argv[1] == "render":
        record_rendered()
    else:
        rehearse(Path(sys.argv[2]))
