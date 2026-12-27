"""The real architectures at toy size, built from the pinned config files. Needs transformers."""

import json
from pathlib import Path
from typing import Any

CONFIGS = Path(__file__).parent / "train" / "fixtures" / "configs"
TEXT = {
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "global_head_dim": 16,
    "num_global_key_value_heads": 2,
    "num_hidden_layers": 8,
    "layer_types": [*["sliding_attention"] * 2, "full_attention", "sliding_attention"] * 2,
    "num_kv_shared_layers": 4,
    "hidden_size_per_layer_input": 8,
    "sliding_window": 16,
}
TOWER = {
    "hidden_size": 32,
    "intermediate_size": 32,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 16,
}


def tiny(name: str, vocabulary: int, seed: int = 0, **changes: Any) -> Any:
    """Keeps every switch of the real model: shared keys, sliding windows, softcapped logits.

    `changes` replaces sizes of the text model where the real one has them.
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    raw = json.loads((CONFIGS / f"{name}.json").read_text("utf-8"))
    text = raw.get("text_config", raw)
    # The 31B shares no layers and has no per-layer inputs. Zero and null keep their meaning.
    text |= {key: value for key, value in (TEXT | changes).items() if text.get(key)}
    if text.get("layer_types") and not text.get("sliding_window"):
        text["layer_types"] = ["full_attention"] * len(text["layer_types"])
    text["vocab_size"] = vocabulary
    if text.get("vocab_size_per_layer_input"):
        text["vocab_size_per_layer_input"] = vocabulary
    if "text_config" in raw:
        for part in ("vision_config", "audio_config"):
            if raw.get(part):
                raw[part] |= {k: v for k, v in TOWER.items() if raw[part].get(k)}
    for part in (raw, text):
        for key in [k for k in part if k.endswith(("_token_id", "_token_index"))]:
            if isinstance(part[key], int) and part[key] >= vocabulary:
                part[key] = vocabulary - 1
    kind = raw.pop("model_type")
    raw.pop("dtype", None)
    config = AutoConfig.for_model(kind, **raw)
    torch.manual_seed(seed)
    loader = AutoModelForImageTextToText if "text_config" in raw else AutoModelForCausalLM
    return loader.from_config(config, dtype=torch.float32)
