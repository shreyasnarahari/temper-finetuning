"""Load a frozen base with a fresh adapter, and prove that only the adapter can train."""

from collections import Counter
from typing import Any

import torch
from torch import nn

from .config import ConfigError, RunConfig
from .scratch.lora import FROZEN_TOWERS, Match, find_targets


def load_model(config: RunConfig) -> tuple[Any, list[Match]]:
    """The base at its pinned revision, wrapped by PEFT. Returns the layers that were covered."""
    return (_unsloth if config.loader == "unsloth" else _transformers)(config)


def _unsloth(config: RunConfig) -> tuple[Any, list[Match]]:
    from unsloth import FastModel

    model, _ = FastModel.from_pretrained(
        config.base.repository,
        revision=config.base.revision,
        max_seq_length=config.context,
        dtype=torch.bfloat16,
        load_in_4bit=config.base.storage == "nf4",
        # Otherwise Unsloth silently loads its own upload instead of the pinned revision.
        use_exact_model_name=True,
        use_gradient_checkpointing="unsloth",
        random_state=config.seed,
    )
    matches = find_targets(model, config.adapter.targets)
    model = FastModel.get_peft_model(
        model,
        r=config.adapter.rank,
        lora_alpha=config.adapter.alpha,
        lora_dropout=config.adapter.dropout,
        bias="none",
        target_modules=list(config.adapter.targets),
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        use_gradient_checkpointing="unsloth",
        random_state=config.seed,
    )
    return model, matches


def _transformers(config: RunConfig) -> tuple[Any, list[Match]]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    if config.base.storage != "bf16":
        raise ConfigError("4-bit storage needs loader: unsloth")
    place = {"revision": config.base.revision}
    settings = AutoConfig.from_pretrained(config.base.repository, **place)
    multimodal = settings.get_text_config() is not settings
    kind = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    model = kind.from_pretrained(config.base.repository, dtype=torch.bfloat16, **place)
    return attach(model, config)


def attach(model: Any, config: RunConfig) -> tuple[Any, list[Match]]:
    """Name every layer by its full path, so that nothing outside the language model can match."""
    from peft import LoraConfig, get_peft_model

    matches = find_targets(model, config.adapter.targets)
    torch.manual_seed(config.seed)
    settings = LoraConfig(
        r=config.adapter.rank,
        lora_alpha=config.adapter.alpha,
        lora_dropout=config.adapter.dropout,
        target_modules=[match.path for match in matches],
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, settings), matches


def inventory(model: nn.Module, matches: list[Match], config: RunConfig) -> dict[str, Any]:
    """Compare every trainable tensor with the layers that should have an adapter."""
    rank = config.adapter.rank
    expected = {
        f"{match.path}.lora_{which}": shape
        for match in matches
        for which, shape in (
            ("A", (rank, match.in_features)),
            ("B", (match.out_features, rank)),
        )
    }
    found: dict[str, tuple[int, ...]] = {}
    dtypes: Counter[str] = Counter()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        short = name.removeprefix("base_model.model.").replace(".default.weight", "")
        if FROZEN_TOWERS.search(short) or short not in expected:
            raise ConfigError(f"{name} is trainable but should be frozen")
        found[short] = tuple(parameter.shape)
        dtypes[str(parameter.dtype)] += 1
    wrong = sorted(name for name, shape in expected.items() if found.get(name) != shape)
    if wrong:
        raise ConfigError(f"{len(wrong)} adapter tensors are missing or misshaped: {wrong[0]}")
    storage = Counter(str(p.dtype) for p in model.parameters() if not p.requires_grad)
    if "torch.float16" in storage:
        # Unsloth falls back to this without an error when it finds no bf16 support.
        raise ConfigError("the base was loaded in float16, not in the configured precision")
    report = {
        "layers": len(matches),
        "projections": dict(sorted(Counter(m.path.rsplit(".", 1)[-1] for m in matches).items())),
        "trainable_parameters": sum(match.parameters(rank) for match in matches),
        "trainable_dtypes": dict(dtypes),
        "frozen_tensors_by_dtype": dict(storage),
        "names": sorted(found),
    }
    if config.base.storage == "nf4":
        report["quantized_layers"] = _require_nf4(model, matches)
    return report


def _require_nf4(model: nn.Module, matches: list[Match]) -> int:
    """Read the storage format from the weights, not from a config that may say something else."""
    wanted = {match.path for match in matches}
    count = 0
    for name, module in model.named_modules():
        path = name.removeprefix("base_model.model.").removesuffix(".base_layer")
        if not name.endswith(".base_layer") or path not in wanted:
            continue
        weight = module.weight
        form = (getattr(weight, "quant_type", None), getattr(weight, "compress_statistics", None))
        if form != ("nf4", True):
            raise ConfigError(f"{path} is not double-quantized NF4: {form}")
        count += 1
    if count != len(matches):
        raise ConfigError(f"{count} of {len(matches)} adapted layers were found for the NF4 check")
    return count
