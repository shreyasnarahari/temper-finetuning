"""A model on disk that is small enough to read: two shards, tied embeddings, a frozen tower."""

import json
import shutil
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file
from settings import ExportConfig

ROOT = Path(__file__).resolve().parents[1]
LAYERS, WIDTH = 2, 4
PROJECTIONS = (
    *("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"),
    *("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"),
)


def config(name="gemma4_e4b", **changes) -> ExportConfig:
    document = yaml.safe_load((ROOT / "configs/export" / f"{name}.yaml").read_text("utf-8"))
    return ExportConfig.model_validate({**document, **changes})


def base_tensors(seed=0):
    torch.manual_seed(seed)

    def weight(*shape):
        return torch.randn(*shape).to(torch.bfloat16)

    language = "model.language_model"
    first = {f"{language}.embed_tokens.weight": weight(16, WIDTH)}
    second = {f"{language}.norm.weight": weight(WIDTH)}
    for number in range(LAYERS):
        shard = first if number == 0 else second
        for name in PROJECTIONS:
            shard[f"{language}.layers.{number}.{name}.weight"] = weight(WIDTH, WIDTH)
    # The tower reuses a projection name and must stay as it is.
    second["model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight"] = weight(4, 4)
    return first, second


def write_base(directory: Path, seed=0, template="{{ bos_token }}", **text) -> Path:
    directory.mkdir(parents=True)
    names = [f"model-{n:05d}-of-00002.safetensors" for n in (1, 2)]
    index = {}
    for name, tensors in zip(names, base_tensors(seed), strict=True):
        save_file(tensors, directory / name, metadata={"format": "pt"})
        index |= dict.fromkeys(tensors, name)
    document = {"metadata": {"total_size": 1}, "weight_map": index}
    (directory / "model.safetensors.index.json").write_text(json.dumps(document), "utf-8")
    settings = {"num_hidden_layers": LAYERS, "vocab_size": 16, **text}
    (directory / "config.json").write_text(
        json.dumps({"tie_word_embeddings": True, "text_config": settings}), "utf-8"
    )
    (directory / "chat_template.jinja").write_text(template, "utf-8")
    # Mistral's own copy of the original weights. It must never reach an export.
    save_file({"layers.0.wq.weight": torch.zeros(2, 2)}, directory / "consolidated.safetensors")
    (directory / "params.json").write_text("{}", "utf-8")
    return directory


def write_adapter(directory: Path, rank=1, alpha=2, seed=1, skip=(), **settings) -> Path:
    directory.mkdir(parents=True)
    torch.manual_seed(seed)
    tensors = {}
    for number in range(LAYERS):
        for name in PROJECTIONS:
            path = f"model.language_model.layers.{number}.{name}"
            if path not in skip:
                stem = f"base_model.model.{path}"
                tensors[f"{stem}.lora_A.weight"] = torch.randn(rank, WIDTH)
                tensors[f"{stem}.lora_B.weight"] = torch.randn(WIDTH, rank)
    save_file(tensors, directory / "adapter_model.safetensors")
    document = {"peft_type": "LORA", "r": rank, "lora_alpha": alpha, "bias": "none", **settings}
    (directory / "adapter_config.json").write_text(json.dumps(document), "utf-8")
    return directory


def copy(source: Path, target: Path) -> Path:
    shutil.copytree(source, target)
    return target
