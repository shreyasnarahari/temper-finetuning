"""FP8 and AWQ copies of a merged model, made with llm-compressor. Needs the `export` group.

    python packages/export/quantize.py --config configs/export/ministral3_14b.yaml --merged <dir>

Four behaviors of llm-compressor 0.15 do not suit our models (docs/adr/0008-export.md):

- It has no AWQ mapping for Gemma 4 and falls back to Llama's, which changes the model's output.
- Its built-in mapping for Ministral stops at the vision tower.
- Its layer-by-layer calibration gives Gemma E4B's sharing layers no keys and values.
- It saves Gemma's tied output matrix a second time.
"""

import json
import shutil
from collections import Counter, UserDict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from typing import Any

import typer
from artifacts import Build, BuildError, Recipe, file_sha256, load, make, measured
from merge import KEPT, load_weights, unused_tensors
from settings import ExportConfig, load_config
from weights import projections, read_model, stored_precision

FP8 = {
    "scheme": "FP8_DYNAMIC",
    "weights": "per channel, static",
    "activations": "per token, dynamic",
}
AWQ = {"scheme": "W4A16", "group_size": 128, "symmetric": True, "duo_scaling": "both", "n_grid": 20}
# These stay in bf16: they are small, or the text model never runs them.
EXCLUDED = (
    "re:.*lm_head$",
    "re:.*embed_tokens.*",
    "re:.*vision_tower.*",
    "re:.*audio_tower.*",
    "re:.*embed_vision.*",
    "re:.*embed_audio.*",
    "re:.*multi_modal_projector.*",
    "re:.*per_layer.*",
)


def tools() -> dict[str, str]:
    names = ("llmcompressor", "compressed-tensors", "transformers", "torch")
    return {name: metadata.version(name) for name in names}


PARAMETERS = (".weight_scale", ".weight_packed", ".weight_shape", ".weight_zero_point")


def _added(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    return sorted(n for n in after if n not in before and not n.endswith(PARAMETERS))


def drop_tied_copy(directory: Path, merged: Path) -> None:
    """Remove a second copy of the embeddings, if that is what the library added."""
    from safetensors.torch import load_file, safe_open, save_file

    before, after = read_model(merged), read_model(directory)
    for name in _added(before, after):
        table = next((n for n in after if n.endswith("language_model.embed_tokens.weight")), None)
        if not name.endswith("lm_head.weight") or table is None:
            continue  # check() refuses it
        with safe_open(directory / after[table].file, "pt") as handle:
            original = handle.get_tensor(table)
        path = directory / after[name].file
        tensors = load_file(path)
        if not original.equal(tensors.pop(name)):
            raise BuildError(f"{name} is no longer the same matrix as {table}")
        save_file(tensors, path, metadata={"format": "pt"})
        index = directory / "model.safetensors.index.json"
        if index.exists():
            document = json.loads(index.read_text("utf-8"))
            del document["weight_map"][name]
            index.write_text(json.dumps(document, indent=2) + "\n", "utf-8")


def check(directory: Path, merged: Path, precision: str) -> dict[str, Any]:
    """Every projection of the language model is quantized, and nothing else is."""
    config = json.loads((merged / "config.json").read_text("utf-8"))
    before, after = read_model(merged), read_model(directory)
    unused = unused_tensors(config, set(before))
    wanted = {n.removesuffix(".weight") for n in projections(before) if n not in unused}
    kinds = {"F8_E4M3", "I32"}
    found = {n.rpartition(".")[0] for n, t in after.items() if t.dtype in kinds}
    if missed := sorted(wanted - found):
        raise BuildError(f"{len(missed)} layers were not quantized, for example {missed[0]}")
    if extra := sorted(found - wanted):
        raise BuildError(f"{len(extra)} layers should have stayed in bf16, for example {extra[0]}")
    if (actual := stored_precision(directory)) != precision:
        raise BuildError(f"the weights are stored as {actual}, not {precision}")
    lost = sorted(n for n in before if n not in unused and n.removesuffix(".weight") not in found)
    if gone := [name for name in lost if name not in after]:
        raise BuildError(f"{len(gone)} tensors are missing, for example {gone[0]}")
    if added := _added(before, after):
        raise BuildError(f"{len(added)} tensors were added, for example {added[0]}")
    return {
        "quantized_layers": len(found),
        "tensor_types": dict(sorted(Counter(t.dtype for t in after.values()).items())),
    }


def finish(directory: Path, merged: Path) -> None:
    """The merged model's own files, plus the quantization settings in its config."""
    saved = json.loads((directory / "config.json").read_text("utf-8"))["quantization_config"]
    for path in directory.iterdir():
        if path.suffix != ".safetensors" and path.name != "model.safetensors.index.json":
            path.unlink() if path.is_file() else shutil.rmtree(path)
    for name in KEPT:
        if name != "model.safetensors.index.json" and (merged / name).exists():
            shutil.copyfile(merged / name, directory / name)
    config = json.loads((merged / "config.json").read_text("utf-8"))
    config["quantization_config"] = saved
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n", "utf-8")


# FP8


def fp8(config: ExportConfig, merged: Build, workspace: Path) -> Build:
    """Works on the weight files directly, so a 62 GB model needs little memory."""
    parents = {config.artifact("bf16"): merged.sha256}
    settings = {**FP8, "excluded": list(EXCLUDED)}
    settings["lineage"] = merged.manifest["settings"]["lineage"]
    recipe = Recipe(config.artifact("fp8"), "fp8", parents, settings, tools())

    def write(target: Path) -> dict[str, Any]:
        import torch
        from llmcompressor import model_free_ptq

        document = json.loads((merged.directory / "config.json").read_text("utf-8"))
        unused = unused_tensors(document, set(read_model(merged.directory)))
        facts: dict[str, Any] = {}
        with measured(facts):
            model_free_ptq(
                str(merged.directory),
                str(target),
                scheme=FP8["scheme"],
                ignore=[*EXCLUDED, *sorted(name.removesuffix(".weight") for name in unused)],
                max_workers=1,
                device="cuda" if torch.cuda.is_available() else "cpu",
            )
        finish(target, merged.directory)
        return facts | check(target, merged.directory, "fp8")

    return make(recipe, workspace, write)


# AWQ


def mappings(names: Mapping[str, Any], layers: int) -> list[tuple[str, list[str]]]:
    """(layer whose output is divided, layers whose weights are multiplied), by full name.

    Only pairs that leave the model's output unchanged, which tests/export/test_quantize.py checks.
    Gemma normalizes values after `v_proj`, so `v_proj` and `o_proj` cannot balance each other.
    Ministral's do not have matching shapes. Leaving that pair out is right for all three models.
    """
    found = []
    for number in range(layers):
        at = f"model.language_model.layers.{number}"
        # Gemma has a norm of its own before the MLP. post_attention_layernorm feeds the residual.
        gemma = f"{at}.pre_feedforward_layernorm"
        before_mlp = gemma if gemma in names else f"{at}.post_attention_layernorm"
        for smooth, balance in (
            (f"{at}.input_layernorm", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")),
            (before_mlp, ("mlp.gate_proj", "mlp.up_proj")),
            (f"{at}.mlp.up_proj", ("mlp.down_proj",)),
        ):
            present = [f"{at}.{name}" for name in balance if f"{at}.{name}" in names]
            if smooth not in names or not present:
                raise BuildError(f"{smooth} has nothing to balance; the model has another layout")
            found.append((smooth, present))
    return found


class SharedStates:
    """Gives every calibration batch its own keys and values for the layers that share them.

    The library traces the model layer by layer and passes each one an empty store. It also replays
    attention with trial weights, which must not reach later layers. So each layer gets a copy, and
    only a genuine pass of a whole layer updates the original.
    """

    def __init__(self, layers: Sequence[Any], batches: int) -> None:
        self.kept: list[UserDict] = [UserDict() for _ in range(batches)]
        self.calls: Counter[Any] = Counter()
        self._given: dict[Any, tuple[int, UserDict]] = {}
        self._hooks = [
            hook
            for layer in layers
            for hook in (
                layer.register_forward_pre_hook(self._before, with_kwargs=True),
                layer.register_forward_hook(self._after),
            )
        ]

    def _before(self, module: Any, args: tuple, kwargs: dict[str, Any]) -> Any:
        if args[0].is_meta:  # the library is only tracing
            return None
        index = self.calls[module] % len(self.kept)
        self.calls[module] += 1
        states = UserDict(self.kept[index])
        self._given[module] = (index, states)
        return args, {**kwargs, "shared_kv_states": states}

    def _after(self, module: Any, args: tuple, output: Any) -> None:
        if module in self._given:
            index, states = self._given.pop(module)
            self.kept[index].update(states)

    def close(self) -> None:
        for hook in self._hooks:
            hook.remove()
        passes = {count % len(self.kept) for count in self.calls.values()}
        if len(set(self.calls.values())) != 1 or passes != {0}:
            raise BuildError("the calibration did not run every layer once per batch")


@contextmanager
def shared_states(model: Any, batches: int) -> Iterator[None]:
    text = model.config.get_text_config()
    if not getattr(text, "num_kv_shared_layers", 0):
        yield
        return
    states = SharedStates(model.model.language_model.layers, batches)
    yield
    states.close()


def smooth_and_quantize(model: Any, rows: list[list[int]], tokenizer: Any, **options: Any) -> None:
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from llmcompressor.modifiers.transform.awq import AWQMapping, AWQModifier

    names = {name: module for name, module in model.named_modules() if module is not None}
    pairs = mappings(names, model.config.get_text_config().num_hidden_layers)
    recipe = [
        AWQModifier(
            mappings=[AWQMapping(smooth, balance) for smooth, balance in pairs],
            duo_scaling=AWQ["duo_scaling"],
            n_grid=AWQ["n_grid"],
        ),
        QuantizationModifier(targets=["Linear"], scheme=AWQ["scheme"], ignore=list(EXCLUDED)),
    ]
    data = {"input_ids": rows, "attention_mask": [[1] * len(row) for row in rows]}
    with shared_states(model, len(rows)):
        oneshot(
            model=model,
            processor=tokenizer,
            recipe=recipe,
            dataset=Dataset.from_dict(data),
            num_calibration_samples=len(rows),
            max_seq_length=max(map(len, rows)),
            shuffle_calibration_samples=False,
            pipeline="sequential",
            **options,
        )


def awq(
    config: ExportConfig, merged: Build, rows: list[list[int]], calibration: str, workspace: Path
) -> Build:
    parents = {config.artifact("bf16"): merged.sha256}
    settings = {**AWQ, "excluded": list(EXCLUDED), "calibration_sha256": calibration}
    settings["lineage"] = merged.manifest["settings"]["lineage"]
    recipe = Recipe(config.artifact("awq"), "awq", parents, settings, tools())

    def write(target: Path) -> dict[str, Any]:
        import torch
        from transformers import AutoTokenizer

        if not torch.cuda.is_available():
            raise BuildError("AWQ needs a GPU")
        facts: dict[str, Any] = {"calibration_rows": len(rows)}
        with measured(facts):
            model = load_weights(merged.directory, "cpu")  # layers move to the card one by one
            tokenizer = AutoTokenizer.from_pretrained(merged.directory)
            smooth_and_quantize(model, rows, tokenizer)
            model.save_pretrained(target, save_compressed=True)
        drop_tied_copy(target, merged.directory)
        finish(target, merged.directory)
        return facts | check(target, merged.directory, "awq")

    return make(recipe, workspace, write)


def build(config: ExportConfig, merged: Build, workspace: Path) -> list[Build]:
    from calibration import read_rows

    made = []
    if "fp8" in config.builds:
        made.append(fp8(config, merged, workspace))
    if "awq" in config.builds:
        rows = read_rows(config, Path.cwd())
        digest = file_sha256(config.calibration.manifest)
        made.append(awq(config, merged, rows, digest, workspace))
    return made


def main(
    config: Path = typer.Option(..., "--config"),
    merged: Path = typer.Option(..., help="A finished merge, as merge.py printed it."),
    workspace: Path = typer.Option(Path("outputs/export"), envvar="TEMPER_EXPORT_DIR"),
) -> None:
    """Build the FP8 and AWQ copies of one model."""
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
