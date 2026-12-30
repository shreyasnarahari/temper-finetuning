"""Start the right server for one staged build. Runs in the serving image.

    python packages/export/serve.py --config configs/export/gemma4_e4b.yaml \
        --served-model-name e4-q4 --port 8000

Refuses files that do not match the release, or that hold another precision than their name says.
"""

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import typer
from artifacts import MANIFEST, Build, BuildError, load
from register import STAGED
from settings import ExportConfig, load_config
from weights import read_gguf, stored_precision

LLAMA_SERVER = Path(os.environ.get("TEMPER_LLAMA_CPP", "/opt/llama.cpp")) / "bin" / "llama-server"
# llama-server's defaults change what the model reads and hide what it writes. Our client asks for
# raw text with `tool_choice: none`, and then:
RAW_TEXT = (
    # the default adds "Tool calling is disabled for this response" to the user's message,
    *("--prompt-hints", "off"),
    # the parser would take calls out of the text, and our own one could not read them,
    "--skip-chat-parsing",
    # and without a parser, [TOOL_CALLS] and [ARGS] are dropped unless special tokens are printed.
    "--special",
)


def vllm_command(config: ExportConfig, artifact: str, directory: Path, port: int) -> list[str]:
    command = ["vllm", "serve", str(directory), "--served-model-name", artifact]
    command += ["--host", "0.0.0.0", "--port", str(port), "--dtype", "bfloat16"]
    command += ["--max-model-len", str(config.context), "--gpu-memory-utilization", "0.92"]
    command += ["--max-num-seqs", "64"]
    if config.model.startswith("ministral"):
        return [*command, "--tokenizer-mode", "mistral"]  # as when the base was scored
    # By default vLLM turns message text into a list, because Gemma's template can read one. The
    # template then prints a space after the system prompt that training never had.
    return [*command, "--chat-template-content-format", "string"]


def llama_command(config: ExportConfig, artifact: str, file: Path, port: int) -> list[str]:
    command = [str(LLAMA_SERVER), "--model", str(file), "--alias", artifact, "--offline"]
    command += ["--host", "0.0.0.0", "--port", str(port), "--n-gpu-layers", "all"]
    # One pool of tokens for all slots, so that a long episode can use what short ones leave.
    command += ["--parallel", str(config.gguf.slots), "--kv-unified"]
    command += ["--ctx-size", str(config.gguf.tokens), "--metrics", "--no-ui"]
    return [*command, *RAW_TEXT]


def server_command(config: ExportConfig, artifact: str, directory: Path, port: int) -> list[str]:
    """The command for a verified build. The server later reports `directory` as its model."""
    precision = config.artifacts[artifact]
    if (actual := stored_precision(directory)) != precision:
        raise BuildError(f"{directory} holds {actual} weights, {artifact} should be {precision}")
    if precision in ("q8_0", "q4_k_m"):
        (file,) = directory.glob("*.gguf")
        if "tokenizer.chat_template" not in read_gguf(file).metadata:
            raise BuildError(f"{file} has no chat template, so the server would invent one")
        return llama_command(config, artifact, file, port)
    return vllm_command(config, artifact, directory, port)


def fetch(artifact: str, pins: Mapping[str, Any], target: Path) -> Build:
    """The staged revision, checked file by file against the release."""
    from publish import load_download, open_staging, staged_pin

    if artifact not in pins:
        raise BuildError(f"{artifact} is not staged; {STAGED} does not list it")
    pin = pins[artifact]
    if pin.get("status") == "unavailable":
        raise BuildError(f"{artifact} is unavailable: {pin['reason']}")
    directory = target / f"{artifact}@{pin['revision']}"
    if not (directory / MANIFEST).exists():
        # The manifest is small and can arrive before the weights, so it proves nothing by itself.
        partial = target / f".{directory.name}.partial"
        open_staging(pin["repository"], artifact).download("", partial, pin["revision"])
        partial.rename(directory)
    build = load_download(directory)
    if build.sha256 != pin["sha256"] or build.manifest["artifact"] != artifact:
        raise BuildError(f"{pin['repository']}@{pin['revision']} is not the released {artifact}")
    expected = staged_pin(build.manifest, pin["repository"], pin["revision"])
    if any(pin.get(key) != expected[key] for key in ("parent_sha256", "lineage", "recipe_sha256")):
        raise BuildError(f"{artifact} provenance differs from the staged manifest")
    return build


def environment(values: Mapping[str, str]) -> dict[str, str]:
    """llama-server reads its key from another variable. Without one it would answer anybody."""
    key = values.get("VLLM_API_KEY")
    return {**values, "LLAMA_API_KEY": key} if key else dict(values)


def main(
    context: typer.Context,
    config: Path = typer.Option(..., "--config"),
    artifact: str = typer.Option(..., "--served-model-name", help="Artifact ID, such as e4-q4."),
    port: int = typer.Option(8000),
    directory: Path | None = typer.Option(None, help="A local build, instead of the staged one."),
    target: Path = typer.Option(Path("/tmp/temper-exports"), help="Where to put its files."),
) -> None:
    """Check one build and hand over to vLLM or llama-server. Arguments after `--` go to them."""
    settings = load_config(config)
    try:
        if not os.environ.get("VLLM_API_KEY"):
            raise BuildError("VLLM_API_KEY is not set; endpoints must be authenticated")
        if artifact not in settings.artifacts:
            raise BuildError(f"{config} defines {', '.join(settings.artifacts)}, not {artifact}")
        if directory is None:
            build = fetch(artifact, json.loads(STAGED.read_text("utf-8")), target)
        else:
            build = load(directory)
        command = server_command(settings, artifact, build.directory, port) + context.args
    except (BuildError, OSError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from None
    # The server takes over this process, so signals and exit codes reach it directly.
    os.execvpe(command[0], command, environment(os.environ))


app = typer.Typer(pretty_exceptions_enable=False)
app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})(main)

if __name__ == "__main__":
    app()
