# ruff: noqa: E402
"""Which layers an adapter covers in the four real architectures. Builds them without weights."""

from collections import Counter
from pathlib import Path

import pytest

transformers = pytest.importorskip("transformers", reason="needs the parity group")
pytestmark = pytest.mark.trainer

import torch
from temper_train.scratch.lora import TARGETS, find_targets

CONFIGS = Path(__file__).parents[1] / "fixtures" / "configs"
# Decoder layers, and the projections that some of them do not have:
# - the 10 global layers of the 31B use their keys as values,
# - the last 18 layers of E4B reuse the keys and values of earlier layers.
EXPECTED = {
    "gemma-4-31b": (60, {"v_proj": 50}),
    "gemma-4-e4b": (42, {"k_proj": 24, "v_proj": 24}),
    "ministral-3-14b": (40, {}),
    "smollm3-3b": (36, {}),
}


def build(name):
    config = transformers.AutoConfig.from_pretrained(CONFIGS / f"{name}.json")
    kind = (
        transformers.AutoModelForCausalLM
        if name == "smollm3-3b"
        else transformers.AutoModelForImageTextToText
    )
    with torch.device("meta"):
        return kind.from_config(config)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_only_language_layers_are_covered(name):
    layers, fewer = EXPECTED[name]
    matches = find_targets(build(name))
    assert not [m.path for m in matches if "vision" in m.path or "audio" in m.path]
    counts = Counter(match.path.rsplit(".", 1)[-1] for match in matches)
    assert counts == {**dict.fromkeys(TARGETS, layers), **fewer}
