"""Convert a merged model to GGUF and quantize it with the pinned llama.cpp.

    python packages/export/to_gguf.py --config configs/export/gemma4_e4b.yaml

Not called gguf.py: that is the name of llama.cpp's own module, which transformers looks for.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import typer
from artifacts import Build, BuildError, Recipe, load, make, measured, require_disk
from settings import ExportConfig, Precision, load_config
from weights import Gguf, read_gguf

HOME = Path(os.environ.get("TEMPER_LLAMA_CPP", "/opt/llama.cpp"))
QUANTIZE = {"q8_0": "Q8_0", "q4_k_m": "Q4_K_M"}
# What llama-quantize may store large tensors as. Q4_K_M keeps some layers and the embeddings
# in more bits, by design.
MAIN = {"q8_0": {"Q8_0"}, "q4_k_m": {"Q4_K", "Q6_K"}, "bf16": {"BF16"}}
# Norms, scales, and tensors whose rows do not fill a block of 256.
SMALL = {"F32", "F16", "BF16", "Q8_0", "Q5_0"}
ENDINGS = {  # tokens that must exist, because the server stops at them by name
    "gemma4": ("<turn|>", "<|tool_response>"),
    "ministral3": ("</s>",),
}


def installed(config: ExportConfig, home: Path = HOME) -> dict[str, str]:
    """The llama.cpp on this machine, if it is the pinned one."""
    pins = json.loads(config.llama_cpp.read_text("utf-8"))
    marker = home / "installed.json"
    if not marker.exists():
        raise BuildError(f"llama.cpp is not installed in {home}; see infra/docker")
    found = json.loads(marker.read_text("utf-8"))
    if (found["tag"], found["commit"]) != (pins["tag"], pins["commit"]):
        raise BuildError(f"{home} holds llama.cpp {found['tag']}, the config pins {pins['tag']}")
    return {"llama.cpp": f"{pins['tag']} ({pins['commit'][:12]})"}


def file_of(directory: Path) -> Path:
    found = sorted(directory.glob("*.gguf"))
    if len(found) != 1:
        raise BuildError(f"{directory} has {len(found)} GGUF files, expected one")
    return found[0]


def check_gguf(found: Gguf, merged: Path, precision: str, family: str) -> dict[str, Any]:
    """The header must describe our model, our template and the requested storage."""
    config = json.loads((merged / "config.json").read_text("utf-8"))
    text = config.get("text_config", config)
    data = found.metadata
    architecture = data["general.architecture"]
    template = (merged / "chat_template.jinja").read_text("utf-8")
    tokens = data["tokenizer.ggml.tokens"]
    wrong = []
    if data.get("tokenizer.chat_template") != template:
        wrong.append("another chat template")
    if len(tokens) != text["vocab_size"]:
        wrong.append(f"{len(tokens)} tokens instead of {text['vocab_size']}")
    if data[f"{architecture}.block_count"] != text["num_hidden_layers"]:
        wrong.append("another number of layers")
    wrong += [f"no token {token}" for token in ENDINGS[family] if token not in tokens]
    main = MAIN[precision]
    layers = {n: t for n, t in found.tensors.items() if n.startswith("blk.") and n.count(".") == 3}
    projections = {n: t for n, t in layers.items() if "attn_" in n or "ffn_" in n}
    odd = {n: t for n, t in projections.items() if "norm" not in n and t not in main}
    if odd:
        name = min(odd)
        wrong.append(f"{len(odd)} projections stored otherwise, for example {name} as {odd[name]}")
    if extra := set(found.types) - main - SMALL:
        wrong.append(f"unexpected storage {sorted(extra)}")
    if wrong:
        raise BuildError(f"the GGUF file has {'; '.join(wrong)}")
    return {"architecture": architecture, "tensor_types": found.types, "tokens": len(tokens)}


def _run(command: list[str]) -> None:
    # The converter prints raw token bytes, which need not be valid text.
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        output = result.stdout.decode("utf-8", "replace")
        raise BuildError(f"{Path(command[0]).name} failed: {output[-1500:]}")


def convert(config: ExportConfig, merged: Build, workspace: Path, family: str) -> Build:
    """The bf16 intermediate that both quantized files are made from."""
    name = f"{config.prefix}-gguf"
    recipe = Recipe(name, "bf16", {config.artifact("bf16"): merged.sha256}, tools=installed(config))

    def write(target: Path) -> dict[str, Any]:
        require_disk(target, merged.manifest["bytes"])
        script = HOME / "source" / "convert_hf_to_gguf.py"
        output = target / f"{name}.gguf"
        command = [sys.executable, str(script), str(merged.directory)]
        facts: dict[str, Any] = {}
        with measured(facts):
            _run([*command, "--outtype", "bf16", "--outfile", str(output)])
        return facts | check_gguf(read_gguf(output), merged.directory, "bf16", family)

    return make(recipe, workspace, write)


def quantize(
    config: ExportConfig,
    merged: Build,
    source: Build,
    precision: Precision,
    workspace: Path,
    family: str,
) -> Build:
    name = config.artifact(precision)
    parents = {config.artifact("bf16"): merged.sha256, source.manifest["artifact"]: source.sha256}
    settings = {"lineage": merged.manifest["settings"]["lineage"]}
    recipe = Recipe(name, precision, parents, settings, installed(config))

    def write(target: Path) -> dict[str, Any]:
        output = target / f"{name}.gguf"
        facts: dict[str, Any] = {}
        tool = str(HOME / "bin" / "llama-quantize")
        with measured(facts):
            _run([tool, str(file_of(source.directory)), str(output), QUANTIZE[precision]])
        return facts | check_gguf(read_gguf(output), merged.directory, precision, family)

    return make(recipe, workspace, write)


def build(config: ExportConfig, merged: Build, workspace: Path) -> list[Build]:
    from temper_train.data.families import load_specs

    family = load_specs(config.families)[config.model].parser
    assert family is not None
    wanted: list[Precision] = [p for p in config.builds if p in QUANTIZE]
    source = convert(config, merged, workspace, family)
    return [quantize(config, merged, source, p, workspace, family) for p in wanted]


def main(
    config: Path = typer.Option(..., "--config"),
    merged: Path = typer.Option(..., help="A finished merge, as merge.py printed it."),
    workspace: Path = typer.Option(Path("outputs/export"), envvar="TEMPER_EXPORT_DIR"),
) -> None:
    """Build the GGUF files of one model."""
    try:
        builds = build(load_config(config), load(merged), workspace)
    except BuildError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from None
    for made in builds:
        facts = {"directory": str(made.directory), "sha256": made.sha256, **made.manifest["facts"]}
        typer.echo(json.dumps(facts))


if __name__ == "__main__":
    typer.run(main)
