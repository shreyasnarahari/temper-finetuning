"""Fold one adapter into the original full-precision weights, and prove that it worked.

    python packages/export/merge.py --config configs/export/gemma4_e4b.yaml

The original shards are copied and only the adapted tensors are overwritten in place. That needs
memory for one tensor instead of the whole model, and every other byte stays the original one. The
proof runs in two clean processes: one with the live adapter on the original weights, one with only
the merged files.
"""

import json
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import typer
from artifacts import (
    MANIFEST,
    Build,
    BuildError,
    file_sha256,
    make,
    measured,
    require_disk,
)
from safetensors.torch import load_file, safe_open
from settings import ExportConfig, load_config
from temper_train.scratch.lora import FROZEN_TOWERS, TARGETS
from weights import Tensor, read_model

# Everything a merged model keeps from the original repository, besides its weights. An allow list,
# because Ministral's repository also has `consolidated.safetensors`: the original weights in
# Mistral's own format, which vLLM would load instead of ours.
KEPT = (
    "config.json",
    "generation_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "processor_config.json",
    "preprocessor_config.json",
    "tekken.json",
    "model.safetensors.index.json",
)
WEIGHTS = re.compile(r"^model(-\d{5}-of-\d{5})?\.safetensors$")
# Ministral's template would add its own system prompt, with today's date, to a conversation without
# one. Training and Mistral's tokenizer do not (ADR 0006), so the exported template must not either.
_DEFAULT_PROMPT = "{#- Begin of sequence token. #}"
_NO_DEFAULT_PROMPT = "{%- set default_system_message = '' %}\n" + _DEFAULT_PROMPT
_LAYER = re.compile(r"(?:^|\.)(layers\.(\d+)\..+)$")
PLAIN = {
    "peft_type": "LORA",
    "bias": "none",
    "use_dora": False,
    "use_rslora": False,
    "fan_in_fan_out": False,
    "lora_bias": False,
}
EMPTY = ("rank_pattern", "alpha_pattern", "modules_to_save", "megatron_config", "layer_replication")


@dataclass(frozen=True)
class Delta:
    """One layer's low-rank update."""

    a: torch.Tensor
    b: torch.Tensor
    scale: float

    def onto(self, weight: torch.Tensor) -> torch.Tensor:
        update = self.scale * (self.b.float() @ self.a.float())
        return (weight.float() + update).to(weight.dtype)


def read_adapter(directory: Path) -> dict[str, Delta]:
    """Layer path to update. Refuses every PEFT feature that this merge would silently ignore."""
    settings = json.loads((directory / "adapter_config.json").read_text("utf-8"))
    odd = [k for k, plain in PLAIN.items() if settings.get(k, plain) != plain]
    odd += [k for k in EMPTY if settings.get(k)]
    if odd:
        raise BuildError(f"the adapter uses {', '.join(odd)}, which this merge does not support")
    tensors = load_file(directory / "adapter_model.safetensors")
    scale = settings["lora_alpha"] / settings["r"]
    found: dict[str, Delta] = {}
    for name in sorted(tensors):
        path, _, part = name.removeprefix("base_model.model.").rpartition(".lora_")
        if part == "A.weight":
            other = tensors.get(name.replace(".lora_A.", ".lora_B."))
            if other is None:
                raise BuildError(f"{path} has no second matrix")
            found[path] = Delta(tensors[name], other, scale)
        elif part != "B.weight":
            raise BuildError(f"{name} is not part of a plain LoRA adapter")
    if 2 * len(found) != len(tensors):
        raise BuildError("the adapter has matrices without a partner")
    if any(d.a.shape[0] != settings["r"] or d.b.shape[1] != settings["r"] for d in found.values()):
        raise BuildError("the adapter's matrices do not have the configured rank")
    if not any(bool(delta.b.any()) for delta in found.values()):
        raise BuildError("the adapter is zero, so it was never trained")
    return found


def unused_tensors(config: Mapping[str, Any], names: set[str]) -> set[str]:
    """Tensors in the file that the model never reads. E4B stores keys and values for the layers
    that share those of an earlier one."""
    text = config.get("text_config", config)
    shared = text.get("num_kv_shared_layers") or 0
    first = text["num_hidden_layers"] - shared
    return {
        name
        for name in names
        if shared
        and (match := _LAYER.search(name))
        and int(match[2]) >= first
        and match[1].endswith(("self_attn.k_proj.weight", "self_attn.v_proj.weight"))
    }


def match_layers(
    adapter: Mapping[str, Delta], tensors: Mapping[str, Tensor], config: Mapping[str, Any]
) -> dict[str, Delta]:
    """Tensor name to update. Every projection of the language model must be covered exactly once.

    transformers names some modules differently from the published files, so layers are matched by
    their number and what follows it.
    """
    language = {n: t for n, t in tensors.items() if not FROZEN_TOWERS.search(n)}
    by_layer = {match[1]: n for n in language if (match := _LAYER.search(n))}
    if len(by_layer) != sum(bool(_LAYER.search(n)) for n in language):
        raise BuildError("two tensors of the language model have the same layer name")
    found: dict[str, Delta] = {}
    for path, delta in adapter.items():
        match = _LAYER.search(path)
        name = (
            by_layer.get(f"{match[1]}.weight") if match and not FROZEN_TOWERS.search(path) else None
        )
        if name is None:
            raise BuildError(
                f"the base has no weight for {path}; this adapter is for another model"
            )
        tensor = tensors[name]
        if tensor.shape != (delta.b.shape[0], delta.a.shape[1]):
            raise BuildError(f"{path} has another shape in the base: {tensor.shape}")
        if tensor.dtype != "BF16":
            raise BuildError(f"{name} is stored as {tensor.dtype}; merge into the bf16 original")
        found[name] = delta
    projections = {n for n in language if n.endswith(tuple(f".{t}.weight" for t in TARGETS))}
    missing = projections - found.keys() - unused_tensors(config, projections)
    if missing:
        raise BuildError(f"{len(missing)} layers have no update, for example {min(missing)}")
    return found


def export_template(text: str) -> str:
    if "default_system_message" not in text:
        return text
    if text.count(_DEFAULT_PROMPT) != 1:
        raise BuildError("the template's default system prompt has moved; check it again")
    return text.replace(_DEFAULT_PROMPT, _NO_DEFAULT_PROMPT)


def write_merged(base: Path, adapter: Path, target: Path) -> dict[str, Any]:
    if (base / MANIFEST).exists():
        raise BuildError(f"{base} is a build of ours; an adapter goes into the original weights")
    config = json.loads((base / "config.json").read_text("utf-8"))
    if "quantization_config" in config:
        raise BuildError("the base is quantized; merge into the original full-precision weights")
    tensors = read_model(base)
    updates = match_layers(read_adapter(adapter), tensors, config)
    files = sorted({tensor.file for tensor in tensors.values()})
    require_disk(target, sum((base / name).stat().st_size for name in files))
    for name in KEPT:
        if (base / name).exists():
            shutil.copyfile(base / name, target / name)
    template = target / "chat_template.jinja"
    template.write_text(export_template(template.read_text("utf-8")), "utf-8")
    largest = 0.0
    for name in files:
        shutil.copyfile(base / name, target / name)
        with open(target / name, "r+b") as handle:
            for key, delta in updates.items():
                place = tensors[key]
                if place.file != name:
                    continue
                handle.seek(place.start)
                data = bytearray(handle.read(place.size))
                before = torch.frombuffer(data, dtype=torch.bfloat16).view(place.shape)
                after = delta.onto(before)
                if not torch.isfinite(after).all():
                    raise BuildError(f"{key} is not finite after the merge")
                largest = max(largest, float((after.float() - before.float()).abs().max()))
                handle.seek(place.start)
                handle.write(after.contiguous().view(torch.uint8).numpy().tobytes())
    return {
        "layers": len(updates),
        "largest_change": largest,
        "scale": next(iter(updates.values())).scale,
        "compared": compare_files(base, target, updates),
    }


def compare_files(base: Path, merged: Path, updates: Mapping[str, Delta]) -> dict[str, int]:
    """Read both models again with another library. Only the adapted tensors may differ."""
    before, after = read_model(base), read_model(merged)
    if {n: (t.shape, t.dtype, t.file) for n, t in before.items()} != {
        n: (t.shape, t.dtype, t.file) for n, t in after.items()
    }:
        raise BuildError("the merged model has other tensors than the base")
    same = changed = 0
    for file in sorted({tensor.file for tensor in before.values()}):
        with safe_open(base / file, "pt") as old, safe_open(merged / file, "pt") as new:
            for name in old.keys():  # noqa: SIM118  # not a dict
                left, right = old.get_tensor(name), new.get_tensor(name)
                expected = updates[name].onto(left) if name in updates else left
                if not torch.equal(expected, right):
                    raise BuildError(f"{name} differs from what the merge should have written")
                if torch.equal(left, right):
                    same += 1
                else:
                    changed += 1
    return {"unchanged_tensors": same, "changed_tensors": changed}


# The proof


def compare_with_peft(base: Path, adapter: Path, merged: Path) -> dict[str, int]:
    """Every merged layer is the original plus the update that PEFT computes, rounded once.

    Exact, so a doubled, missing, transposed or wrongly scaled update cannot hide in rounding noise.
    `compare_files` only shows that we wrote what we meant to write.
    """
    from peft import LoraConfig
    from peft.tuners.lora import Linear

    settings = json.loads((adapter / "adapter_config.json").read_text("utf-8"))
    before, after = read_model(base), read_model(merged)
    config = json.loads((base / "config.json").read_text("utf-8"))
    updates = match_layers(read_adapter(adapter), before, config)
    rank, alpha = settings["r"], settings["lora_alpha"]
    elements = 0
    for file in sorted({before[name].file for name in updates}):
        with safe_open(base / file, "pt") as old, safe_open(merged / file, "pt") as new:
            for name in (n for n in updates if before[n].file == file):
                original, found = old.get_tensor(name), new.get_tensor(name)
                shell = torch.nn.Linear(original.shape[1], original.shape[0], bias=False)
                layer = Linear(shell, "default", LoraConfig(r=rank, lora_alpha=alpha), rank, alpha)
                with torch.no_grad():
                    layer.lora_A["default"].weight.copy_(updates[name].a)
                    layer.lora_B["default"].weight.copy_(updates[name].b)
                    update = layer.get_delta_weight("default")
                if not torch.equal((original.float() + update).to(original.dtype), found):
                    raise BuildError(f"{name} is not what PEFT would have merged")
                elements += found.numel()
    if len(after) != len(before):
        raise BuildError("the merged model has another number of tensors")
    return {"layers": len(updates), "elements": elements}


def prompts(config: ExportConfig, family: Any, root: Path) -> list[list[int]]:
    """The first prompts of evenly spaced dev tasks, as the server would build them."""
    from temper_sandbox.core.records import Message
    from temper_sandbox.domains import load_domain
    from temper_train.data.render import inference_prompt

    lines = (root / "configs/eval/tasks/dev.jsonl").read_text("utf-8").splitlines()
    found = []
    for line in lines[:: max(1, len(lines) // config.proof.prompts)][: config.proof.prompts]:
        task = json.loads(line)
        domain, names = load_domain(task["domain"]), set(task["tool_names"])
        messages = [
            Message(role="system", content=domain.system_prompt),
            Message(role="user", content=task["instruction"]),
        ]
        tools = [spec for spec in domain.tools() if spec.name in names]
        text = inference_prompt(family, messages, tools)
        found.append(family.tokenizer.encode(text, add_special_tokens=False).ids)
    return found


@torch.no_grad()
def capture(model: Any, inputs: list[list[int]], new_tokens: int, stop: set[int]) -> dict[str, Any]:
    """The logits after each prompt, and the greedy continuation."""
    logits, replies = [], []
    for ids in inputs:
        found = model(input_ids=torch.tensor([ids], device=model.device), use_cache=True)
        logits.append(found.logits[0, -1].float().cpu())
        reply = [int(logits[-1].argmax())]
        while reply[-1] not in stop and len(reply) < new_tokens:
            step = torch.tensor([reply[-1:]], device=model.device)
            found = model(input_ids=step, past_key_values=found.past_key_values, use_cache=True)
            reply.append(int(found.logits[0, -1].argmax()))
        replies.append(reply)
    return {"logits": torch.stack(logits), "replies": replies}


def load_weights(directory: Path, device: str | None = None) -> Any:
    """A merged model, from its files alone."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    settings = AutoConfig.from_pretrained(directory)
    multimodal = settings.get_text_config() is not settings
    kind = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    place = device or _device(directory)
    model, report = kind.from_pretrained(
        directory, dtype=torch.bfloat16, output_loading_info=True, device_map=place
    )
    if report["missing_keys"] or report["mismatched_keys"]:
        raise BuildError(f"weights are missing: {sorted(report['missing_keys'])[:3]}")
    return model.eval()


def _device(directory: Path) -> str:
    """The card when the whole model fits with room to run, otherwise the CPU."""
    if not torch.cuda.is_available():
        return "cpu"
    size = sum(path.stat().st_size for path in directory.glob("model*.safetensors"))
    return "cuda" if torch.cuda.mem_get_info()[0] > 1.2 * size else "cpu"


def trace(
    config: ExportConfig,
    weights: Path,
    adapter: Path | None,
    tokenizer: Path,
    root: Path,
    output: Path,
) -> None:
    """Run the fixed prompts. With an adapter, also without it, to know what it changes."""
    from temper_train.data.families import load_specs, open_family

    family = open_family(load_specs(root / config.families)[config.model], tokenizer)
    inputs = prompts(config, family, root)
    stop = {family.token_id(token) for token in family.spec.terminators}
    model = load_weights(weights)
    found = {}
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter)).eval()
        with model.disable_adapter():
            found["base"] = capture(model, inputs, 1, stop)
    elif any(".lora_" in name for name, _ in model.named_modules()):
        raise BuildError("the merged model still has adapter layers")
    found["model"] = capture(model, inputs, config.proof.new_tokens, stop)
    torch.save(found, output)


def judge(
    live: Mapping[str, Any], merged: Mapping[str, Any], limit: float, parse: Callable[[Any], Any]
) -> dict[str, Any]:
    """Does the saved model behave like the live adapter? Changed answers need a person.

    `residual` is what the merged model fails to reproduce and `applied` how much of the adapter it
    holds, both relative to the adapter's own effect on the logits. bf16 arithmetic adds noise in
    every layer, so this only finds gross faults. `compare_with_peft` settles whether the weights
    are right.
    """
    base, adapted, found = (
        live["base"]["logits"],
        live["model"]["logits"],
        merged["model"]["logits"],
    )
    effect = adapted - base
    if not bool(effect.any()):
        raise BuildError("the adapter changes nothing on the fixed prompts")
    size = float(effect.pow(2).sum())
    residual = float((found - adapted).pow(2).sum() / size) ** 0.5
    pairs = list(zip(live["model"]["replies"], merged["model"]["replies"], strict=True))
    changed = [i for i, (a, b) in enumerate(pairs) if a != b]
    differs = [i for i in changed if parse(pairs[i][0]) != parse(pairs[i][1])]
    status = "failed" if residual > limit else "investigate" if differs else "passed"
    return {
        "status": status,
        "prompts": len(pairs),
        "residual": residual,
        "allowed_residual": limit,
        "applied": float(((found - base) * effect).sum()) / size,
        "max_logit_error": float((found - adapted).abs().max()),
        "max_adapter_effect": float(effect.abs().max()),
        "token_mismatches": len(changed),
        "changed_replies": differs,
    }


def _parser(config: ExportConfig, root: Path, weights: Path) -> Callable[[list[int]], Any]:
    from temper_engine.parsers import parse_reply
    from temper_sandbox.core.errors import MalformedReplyError
    from temper_train.data.families import load_specs, open_family

    family = open_family(load_specs(root / config.families)[config.model], weights)
    kind = family.spec.parser
    assert kind is not None

    def parse(ids: list[int]) -> Any:
        text = family.tokenizer.decode(ids, skip_special_tokens=False)
        try:
            message = parse_reply(kind, text)
        except MalformedReplyError as error:
            return ("malformed", error.reason)
        return message.content, [(call.name, call.arguments) for call in message.tool_calls]

    return parse


def prove(
    config: ExportConfig, path: Path, base: Path, adapter: Path, build: Build, scratch: Path
) -> dict[str, Any]:
    """Two clean processes. The second one is not even told where the adapter is."""
    scratch.mkdir(parents=True, exist_ok=True)
    here = [sys.executable, str(Path(__file__).resolve()), "--config", str(path)]
    runs = {
        "live": ["--trace", str(base), "--adapter", str(adapter)],
        "merged": ["--trace", str(build.directory)],
    }
    found, facts = {}, {}
    for name, options in runs.items():
        output = scratch / f"{name}.pt"
        measures: dict[str, Any] = {}
        with measured(measures):
            files = ["--tokenizer", str(base), "--output", str(output)]
            subprocess.run([*here, *options, *files], check=True)
        found[name] = torch.load(output, weights_only=True)
        facts[name] = measures
    exact = compare_with_peft(base, adapter, build.directory)
    parse = _parser(config, Path.cwd(), base)
    verdict = judge(found["live"], found["merged"], config.proof.residual, parse)
    return {
        **verdict,
        "equal_to_peft": exact,
        "processes": facts,
        "command": f"merge.py --config {path} --trace <merged>",
    }


# Inputs


def fetch_base(config: ExportConfig) -> Path:
    """The pinned original, checked against the pinned tokenizer files."""
    from huggingface_hub import snapshot_download
    from temper_train.data.families import load_specs, open_family

    wanted = [*KEPT, "model.safetensors", "model-*.safetensors"]
    directory = Path(
        snapshot_download(
            config.base.repository, revision=config.base.revision, allow_patterns=wanted
        )
    )
    spec = load_specs(config.families)[config.model]
    if (spec.repository, spec.revision) != (config.base.repository, config.base.revision):
        raise BuildError(f"{config.model} was trained with the tokenizer of {spec.repository}")
    open_family(spec, directory)
    return directory


def fetch_adapters(config: ExportConfig, target: Path) -> list[tuple[Path, dict[str, Any]]]:
    """Every selected checkpoint in training order, with the manifest it was saved with."""
    from temper_train.hub_ckpt import open_store
    from temper_train.parents import WEIGHTS as ADAPTER
    from temper_train.parents import fetch_checkpoint

    config.pinned()
    found = []
    for adapter in config.adapters:
        if adapter.step is None or adapter.revision is None:
            raise BuildError(f"{adapter.id} is not pinned, so the ancestry cannot be checked")
        store = open_store(adapter.run)
        got = fetch_checkpoint(store, adapter.step, adapter.revision, target / adapter.run)
        actual = got.manifest["files"][ADAPTER]["sha256"]
        if actual != adapter.adapter_sha256:
            raise BuildError(f"the adapter of {adapter.run} is {actual}, not the pinned one")
        found.append((got.directory, got.manifest))
    return found


def merge(
    config: ExportConfig, base: Path, adapter: Path, workspace: Path, artifact: str = ""
) -> Build:
    """Deterministic: any machine makes the same bytes from the same base and adapter."""
    parents = {
        f"{config.base.repository}@{config.base.revision}": file_sha256(base / "config.json"),
        config.final.id: file_sha256(adapter / "adapter_model.safetensors"),
    }
    if config.final.pinned and parents[config.final.id] != config.final.adapter_sha256:
        raise BuildError(f"{config.final.id} differs from the pinned adapter")
    recipe = config.merge_recipe(parents, artifact)

    def write(target: Path) -> dict[str, Any]:
        facts: dict[str, Any] = {}
        with measured(facts):
            facts |= write_merged(base, adapter, target)
        return facts

    return make(recipe, workspace, write)


def main(
    config: Path = typer.Option(..., "--config"),
    workspace: Path = typer.Option(Path("outputs/export"), envvar="TEMPER_EXPORT_DIR"),
    report: Path = typer.Option(Path("docs/results/m7/merges"), help="Where the proof goes."),
    trace_weights: Path | None = typer.Option(None, "--trace", hidden=True),
    adapter: Path | None = typer.Option(None, hidden=True),
    tokenizer: Path | None = typer.Option(None, hidden=True),
    output: Path | None = typer.Option(None, hidden=True),
) -> None:
    """Merge the selected adapter and compare the result with the live policy."""
    settings = load_config(config)
    if trace_weights is not None:
        assert output is not None and tokenizer is not None
        return trace(settings, trace_weights, adapter, tokenizer, Path.cwd(), output)
    try:
        from register import check_lineage

        checkpoints = fetch_adapters(settings, workspace / "adapters")
        check_lineage(settings, [manifest for _, manifest in checkpoints])
        base, last = fetch_base(settings), checkpoints[-1][0]
        build = merge(settings, base, last, workspace)
        verdict = prove(settings, config, base, last, build, workspace / "traces")
    except BuildError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from None
    document = {"sha256": build.sha256, "parents": build.manifest["parents"], **verdict}
    document["merge"] = build.manifest["facts"]
    report.mkdir(parents=True, exist_ok=True)
    (report / f"{settings.model}.json").write_text(json.dumps(document, indent=2) + "\n", "utf-8")
    typer.echo(json.dumps(document, indent=2))
    raise typer.Exit(0 if verdict["status"] == "passed" else 1)


if __name__ == "__main__":
    typer.run(main)
