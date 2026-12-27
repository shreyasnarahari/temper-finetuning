"""Model and dataset cards, written from the release files and checked before they are used.

    python packages/export/cards.py --manifest docs/results/m7/release.json

A missed target, a missing number, an unavailable format and a withheld source are all stated. A
card remembers a digest of the numbers it was written from, so a rerun makes an old card invalid.
"""

import csv
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import typer
import yaml
from artifacts import Build, BuildError, Recipe, load, make
from pydantic import BaseModel, ConfigDict, model_validator
from register import RELEASE, BuildNode, ModelEntry, Release, read_release
from temper_sandbox.core.hashing import stable_hash

SOURCES = Path("configs/data/sources.yaml")
METRICS = {
    "test_success_at_1": "Test, success@1",
    "heldout_success_at_1": "Held-out domain, success@1",
    "heldout_pass_at_3": "Held-out domain, all of 3 attempts",
    "no_call_accuracy": "Answers without an unneeded call",
    "bfcl_v4_subset": "BFCL v4 subset",
    "ifeval_strict": "IFEval, strict",
}
FORMATS = {
    "bf16": "Full precision (bf16 safetensors)",
    "fp8": "FP8, dynamic activations (compressed-tensors)",
    "awq": "AWQ, 4 bits, groups of 128 (compressed-tensors)",
    "q8_0": "GGUF Q8_0",
    "q4_k_m": "GGUF Q4_K_M",
}
PLACEHOLDER = re.compile(r"\bTODO\b|\bTBD\b|\bNone\b|\bnan\b|\{\{|<namespace>|\bnull\b|\bXXX\b")
PRIVATE_LINK = re.compile(
    r"docs/results/m\d/reviews|\btemper-(?:ckpt|data)\b|/home/|/mnt/|https?://\S*[?&](?:token|sig)="
)
_ID, _EVIDENCE = re.compile(r"<!-- artifact: (\S+) -->"), re.compile(r"<!-- evidence: (\w+) -->")


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    name: str
    origin: str
    license: str | None
    credit: str
    stages: tuple[str, ...]
    redistribute: bool
    reason: str | None = None
    use_limit: str | None = None

    @model_validator(mode="after")
    def _is_explained(self) -> "Source":
        if not self.redistribute and not self.reason:
            raise ValueError(f"{self.id} is withheld without a reason")
        if self.redistribute and not self.license:
            raise ValueError(f"{self.id} cannot be passed on without a license")
        return self


@dataclass(frozen=True)
class Evidence:
    """Everything a card may quote."""

    release: Release
    stages: Sequence[Mapping[str, str]]
    exports: Sequence[Mapping[str, str]]
    sources: Sequence[Source]
    excluded: Sequence[Mapping[str, str]]
    read_on: str


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_evidence(manifest: Path, sources: Path = SOURCES) -> Evidence:
    document = yaml.safe_load(sources.read_text("utf-8"))
    return Evidence(
        release=read_release(manifest),
        stages=read_csv(manifest.with_name("stages.csv")),
        exports=read_csv(manifest.with_name("exports.csv")),
        sources=[Source.model_validate(row) for row in document["sources"]],
        excluded=document["excluded"],
        read_on=str(document["read_on"]),
    )


def _of(evidence: Evidence, artifact: str) -> tuple[ModelEntry, BuildNode]:
    for model in evidence.release.models:
        for build in model.builds:
            if build.id == artifact:
                return model, build
    raise BuildError(f"the release has no build called {artifact}")


def used_sources(evidence: Evidence, model: ModelEntry) -> list[Source]:
    stages = {adapter.stage for adapter in model.adapters}
    return [source for source in evidence.sources if stages & set(source.stages)]


def evidence_digest(evidence: Evidence, artifact: str) -> str:
    """Changes with every number, status and source that the card shows."""
    model, build = _of(evidence, artifact)
    return stable_hash(
        [
            build.model_dump(mode="json"),
            [adapter.model_dump(mode="json") for adapter in model.adapters],
            [dict(row) for row in evidence.stages if row["model"] == model.model],
            [dict(row) for row in evidence.exports if row["model"] == model.model],
            [source.model_dump(mode="json") for source in used_sources(evidence, model)],
        ]
    )


def _percent(value: str) -> str:
    return f"{float(value) * 100:.1f}%" if value else "not measured"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [f"| {' | '.join(header)} |", f"| {' | '.join('---' for _ in header)} |"]
    return [*lines, *(f"| {' | '.join(row)} |" for row in rows), ""]


def _size(count: int | None) -> str:
    return f"{count / 1e9:.1f} GB" if count else "unknown"


def _gap(row: Mapping[str, str]) -> str:
    if not row["difference_points"]:
        return "not measured"
    low, high = float(row["low"]), float(row["high"])
    return f"{float(row['difference_points']):+.2f} ({low:+.1f} to {high:+.1f})"


def _status(model: ModelEntry) -> list[str]:
    last = model.adapters[-1]
    if last.quality == "exploratory":
        return [f"> **Exploratory.** This model missed a target of its plan: {last.note}", ""]
    if last.quality == "undecided":
        return ["> **Undecided.** The acceptance of this model has not been recorded.", ""]
    return []


def _stage_section(evidence: Evidence, model: ModelEntry) -> list[str]:
    rows = [row for row in evidence.stages if row["model"] == model.model]
    header = ["Measure", *(row["stage"].upper() for row in rows)]
    body = [[label, *(_percent(row[name]) for row in rows)] for name, label in METRICS.items()]
    lines = ["## Results by training stage", "", *_table(header, body)]
    for row in rows:
        if row["acceptance"] == "missed":
            lines.append(f"- **{row['stage'].upper()} missed its target.**")
        if row["missing"]:
            lines.append(f"- {row['stage'].upper()}, not measured: {row['missing']}.")
    return [*lines, ""]


def _format_section(evidence: Evidence, model: ModelEntry) -> list[str]:
    lines = ["## Formats", ""]
    body = []
    for build in model.builds:
        if not build.scored:
            continue
        found = {r["split"]: r for r in evidence.exports if r["artifact"] == build.id}
        verdicts = {row["tolerance"] for row in found.values()}
        body.append(
            [
                f"`{build.id}`" + (" (reference)" if build.id == model.reference else ""),
                FORMATS[build.precision],
                _size(build.bytes),
                *(_gap(found[split]) if split in found else "not measured" for split in SPLITS),
                "missed" if "missed" in verdicts else "/".join(sorted(verdicts)),
            ]
        )
    header = ["Build", "Format", "Size", "Test, points", "Held-out, points", "Within 2 points"]
    lines += _table(header, body)
    lines += [
        f"Differences are paired by task, against `{model.reference}`, with 95% intervals.",
        "",
    ]
    gone = [b for b in model.builds if b.scored and b.status in ("missing", "unavailable")]
    lines += [f"- `{build.id}` is {build.status}: {build.reason}." for build in gone]
    return [*lines, ""]


SPLITS = ("test", "heldout")


def _load_section(model: ModelEntry, build: BuildNode, place: str | None, tag: str) -> list[str]:
    if place is None:
        return ["## Use", "", "This build has not been published.", ""]
    thinking = {"enable_thinking": False} if model.model.startswith("gemma") else None
    lines = ["## Use", "", "```bash"]
    if build.precision.startswith("q"):
        file = f"{build.id}.gguf"
        lines += [
            f"hf download {place} {file} --revision {tag} --local-dir .",
            f"llama-server --model {file} --alias {build.id} --ctx-size 16384 --port 8000",
        ]
    else:
        prompt = "chat-template-content-format string" if thinking else "tokenizer-mode mistral"
        parser = "gemma4" if thinking else "mistral"
        lines += [
            f"vllm serve {place} --revision {tag} \\",
            f"  --served-model-name {build.id} --max-model-len 16384 --{prompt} \\",
            f"  --enable-auto-tool-choice --tool-call-parser {parser}",
        ]
    lines.append("```")
    body: dict[str, Any] = {
        "model": build.id,
        "messages": [{"role": "user", "content": "Is the flag beta on?"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "ops__get_flag",
                    "description": "Read one flag.",
                    "parameters": {
                        "type": "object",
                        "properties": {"key": {"type": "string"}},
                        "required": ["key"],
                    },
                },
            }
        ],
        "temperature": 0,
    }
    if thinking:
        body["chat_template_kwargs"] = thinking
    lines += ["", "```bash", "curl http://localhost:8000/v1/chat/completions \\"]
    lines += ["  -H 'Content-Type: application/json' \\", f"  -d '{json.dumps(body)}'", "```", ""]
    if build.precision.startswith("q"):
        lines += [
            "To read tool calls from the raw text yourself, add `--prompt-hints off "
            "--skip-chat-parsing --special`. With `tool_choice: none`, llama-server otherwise adds "
            "a sentence to the prompt that forbids tools.",
            "",
        ]
    if thinking:
        lines += ["The model was trained and evaluated with thinking switched off.", ""]
    else:
        lines += [
            "The chat template has no default system prompt. The original one adds a long text "
            "with today's date, which this model never saw in training.",
            "",
        ]
    return lines


def model_card(evidence: Evidence, artifact: str, repository: str | None = None) -> str:
    """`repository` is where readers will find this build. The release name is its tag."""
    model, build = _of(evidence, artifact)
    origin, last = model.bases[0], model.adapters[-1]
    source, _, revision = origin.id.partition("@")
    sources = used_sources(evidence, model)
    limits = sorted({source.use_limit for source in sources if source.use_limit})
    front = {
        **(
            {"license": "other", "license_name": "research-only"}
            if limits
            else {"license": "apache-2.0"}
        ),
        "base_model": source,
        "base_model_relation": "finetune" if build.precision == "bf16" else "quantized",
        "pipeline_tag": "text-generation",
        "tags": ["tool-use", "lora", *(a.stage for a in model.adapters)],
    }
    lines = ["---", yaml.safe_dump(front, sort_keys=False).strip(), "---"]
    lines += [f"<!-- artifact: {build.id} -->"]
    lines += [f"<!-- evidence: {evidence_digest(evidence, artifact)} -->", ""]
    lines += [f"# {model.title}: {FORMATS[build.precision]}", "", *_status(model)]
    lines += [
        f"A small model that uses tools, made from [{source}](https://huggingface.co/{source})"
        f" at revision `{revision}`. Code graded every trajectory and every reward; no model "
        "did.",
        "",
    ]
    if limits:
        lines += [f"**Use: {', '.join(limits)}**, because some training data has that limit.", ""]
    lines += ["## Lineage", ""]
    for adapter in model.adapters:
        pin = f"step {adapter.step}" if adapter.step else "not selected yet"
        lines.append(f"- {adapter.stage.upper()}: `{adapter.id}`, {pin}")
    parents = ", ".join(f"`{name}`" for name in build.parents)
    lines += [f"- `{build.id}` was made from {parents}", ""]
    if len(model.adapters) > 1:
        lines += [
            f"{last.stage.upper()} trained the SFT adapter further. One adapter was merged, into "
            "the original bf16 weights.",
            "",
        ]
    if build.tools:
        lines += [f"Made with {', '.join(f'{k} {v}' for k, v in sorted(build.tools.items()))}.", ""]
    lines += _stage_section(evidence, model) + _format_section(evidence, model)
    lines += _load_section(model, build, repository, evidence.release.release)
    lines += ["## Training data", ""]
    lines += _table(
        ["Source", "License", "Credit"],
        [[s.name, s.license or "not licensed for reuse", s.credit] for s in sources],
    )
    lines += [f"Terms were read on {evidence.read_on}.", "", "## Limits", ""]
    lines += [
        "- The held-out domain has 100 tasks, so its intervals are wide.",
        "- Tasks are synthetic and in English. Real tools fail in more ways.",
        "- The original model's pretraining data is unknown. It may contain public benchmarks.",
        "- Only the text part was trained. Images and audio were not evaluated.",
    ]
    changed = [r for r in evidence.exports if r["artifact"] == build.id and r["reason"]]
    lines += [f"- Not compared on the {row['split']} split: {row['reason']}." for row in changed]
    return "\n".join(lines) + "\n"


def dataset_card(evidence: Evidence, manifest: Mapping[str, Any]) -> str:
    """The card of a data version. Rows that may not be passed on are listed with the reason."""
    rows: dict[tuple[str, str], int] = {}
    for entry in manifest["files"]:
        key = (entry["source"], entry["license"])
        rows[key] = rows.get(key, 0) + entry["rows"]
    known = {source.id: source for source in evidence.sources}
    names = {"teacher": "temper"}
    lines = [f"# Temper dataset {manifest['version']}", ""]
    lines += ["Verified tool-use trajectories, and the public rows that were mixed with them.", ""]
    body = []
    for (source, license), count in sorted(rows.items()):
        found = known.get(names.get(source, source))
        if found is None:
            raise BuildError(f"{SOURCES} says nothing about {source}")
        state = "included" if found.redistribute else f"withheld: {found.reason}"
        body.append([found.name, str(count), license, found.credit, state])
    lines += _table(["Source", "Rows", "License", "Credit", "Published"], body)
    coverage = manifest.get("coverage")
    if coverage:
        shares = ", ".join(f"{k} {v}" for k, v in sorted(coverage["behaviors"].items()))
        lines += [f"Sandbox rows by behavior: {shares}.", ""]
    audit = manifest.get("audits", {}).get("publication", {}).get("current")
    if audit:
        lines += [f"A person judged {audit['correct']} of {audit['reviewed']} rows correct.", ""]
    else:
        lines += ["No person has audited this version yet.", ""]
    lines += [
        "## How rows were checked",
        "",
        "- Sandbox rows: every trajectory was replayed, and code compared the final state.",
        "- Imported rows: only their structure was checked. Nobody ran their tools.",
        "- A row that shares 13 consecutive words with an evaluation task was dropped.",
        "",
        "## Left out",
        "",
        *(f"- {row['name']}: {row['reason']}." for row in evidence.excluded),
    ]
    return "\n".join(lines) + "\n"


def public_files(manifest: Mapping[str, Any], sources: Sequence[Source]) -> dict[str, list[str]]:
    """Which files of a data version may be uploaded, and which stay private."""
    known = {source.id: source for source in sources}
    found: dict[str, list[str]] = {"publish": [], "withhold": []}
    for entry in manifest["files"]:
        source = known.get({"teacher": "temper"}.get(entry["source"], entry["source"]))
        free = entry["public"] and source is not None and source.redistribute
        # Rows that were written under another license keep it.
        free = free and source is not None and entry["license"] == source.license
        found["publish" if free else "withhold"].append(entry["path"])
    return found


def card_problems(text: str, evidence: Evidence, artifact: str) -> list[str]:
    """Why this card may not be published."""
    model, _ = _of(evidence, artifact)
    found = []
    if match := PLACEHOLDER.search(text):
        found.append(f"unresolved placeholder {match[0]!r}")
    if match := PRIVATE_LINK.search(text):
        found.append(f"private reference {match[0]!r}")
    for source in used_sources(evidence, model):
        if source.credit not in text:
            found.append(f"no credit for {source.name}")
    name, digest = _ID.search(text), _EVIDENCE.search(text)
    if name is None or name[1] != artifact:
        found.append(f"the card is for {name[1] if name else 'no build'}, not {artifact}")
    if digest is None or digest[1] != evidence_digest(evidence, artifact):
        found.append("the numbers changed since the card was written")
    exploratory = model.adapters[-1].quality == "exploratory"
    if exploratory and "**Exploratory.**" not in text:
        found.append("the exploratory status is missing")
    return found


def with_card(build: Build, evidence: Evidence, repository: str, workspace: Path) -> Build:
    """A copy of a staged build that also holds its card. This is what readers download."""
    artifact = build.manifest["artifact"]
    text = model_card(evidence, artifact, repository)
    if found := card_problems(text, evidence, artifact):
        raise BuildError(f"{artifact}: {'; '.join(found)}")
    parents = {artifact: build.sha256}
    settings = {"evidence": evidence_digest(evidence, artifact), "repository": repository}
    recipe = Recipe(f"{artifact}-release", build.manifest["precision"], parents, settings)

    def write(target: Path) -> dict[str, Any]:
        for name in build.manifest["files"]:
            (target / name).hardlink_to(build.directory / name)
        (target / "README.md").write_text(text, "utf-8")
        return {}

    return make(recipe, workspace, write)


def main(
    manifest: Path = typer.Option(RELEASE),
    output: Path = typer.Option(Path("docs/results/m7/cards")),
    directory: Path | None = typer.Option(None, help="A staged build that should get its card."),
    repository: str | None = typer.Option(None, help="Where readers will find that build."),
    dataset: Path | None = typer.Option(None, help="A data version. Writes its card instead."),
    workspace: Path = typer.Option(Path("outputs/export"), envvar="TEMPER_EXPORT_DIR"),
) -> None:
    """Write and check the card of every scored build."""
    try:
        evidence = read_evidence(manifest)
        if dataset is not None:
            document = json.loads((dataset / "manifest.json").read_text("utf-8"))
            output.mkdir(parents=True, exist_ok=True)
            path = output / f"dataset-{document['version']}.md"
            path.write_text(dataset_card(evidence, document), "utf-8")
            files = public_files(document, evidence.sources)
            typer.echo(json.dumps({"wrote": str(path), **files}, indent=2))
            return
        if directory is not None:
            if repository is None:
                raise BuildError("name the --repository that this card is for")
            made = with_card(load(directory), evidence, repository, workspace)
            typer.echo(json.dumps({"directory": str(made.directory), "sha256": made.sha256}))
            return
        output.mkdir(parents=True, exist_ok=True)
        failed = 0
        for artifact, build in evidence.release.builds().items():
            if not build.scored:
                continue
            text = model_card(evidence, artifact)
            (output / f"{artifact}.md").write_text(text, "utf-8")
            for problem in card_problems(text, evidence, artifact):
                typer.echo(f"{artifact}: {problem}", err=True)
                failed += 1
    except (BuildError, ValueError, FileNotFoundError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from None
    raise typer.Exit(1 if failed else 0)


if __name__ == "__main__":
    typer.run(main)
