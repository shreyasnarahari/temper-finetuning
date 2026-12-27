"""Hand-computed values for the scratch LoRA layer, the injector and the merge guards."""

import pytest

pytest.importorskip("torch")

import torch
from temper_train.scratch.lora import (
    TARGETS,
    InjectionError,
    LoRALinear,
    MergeError,
    adapter_state,
    find_targets,
    inject,
    load_adapter_state,
    merge_all,
    unmerge_all,
)
from torch import nn


def linear(inputs, outputs, weight=None, bias=None):
    layer = nn.Linear(inputs, outputs, bias=bias is not None)
    with torch.no_grad():
        if weight is not None:
            layer.weight.copy_(torch.tensor(weight))
        if bias is not None:
            layer.bias.copy_(torch.tensor(bias))
    return layer


def rank_one():
    """W is the 2 x 2 identity, A is [[1, -1]], B is [[2], [1]] and alpha is 2."""
    layer = LoRALinear(linear(2, 2, [[1.0, 0.0], [0.0, 1.0]]), rank=1, alpha=2)
    with torch.no_grad():
        layer.lora_a.copy_(torch.tensor([[1.0, -1.0]]))
        layer.lora_b.copy_(torch.tensor([[2.0], [1.0]]))
    return layer


def test_the_rank_one_fixture_matches_the_values_worked_out_by_hand():
    layer = rank_one()
    x = torch.tensor([[2.0, 3.0]], requires_grad=True)
    y = layer(x)
    assert y.tolist() == [[-2.0, 1.0]]
    y.sum().backward()
    assert layer.lora_a.grad.tolist() == [[12.0, 18.0]]
    assert layer.lora_b.grad.tolist() == [[-2.0], [-2.0]]
    assert x.grad.tolist() == [[7.0, -5.0]]
    assert layer.base.weight.grad is None


def test_merge_and_unmerge_round_trip():
    layer = rank_one().eval()
    x = torch.tensor([[2.0, 3.0]])
    assert layer.merge()
    assert layer.base.weight.tolist() == [[5.0, -4.0], [2.0, -1.0]]
    assert layer(x).tolist() == [[-2.0, 1.0]]
    assert not layer.merge(), "a second merge must not add the product again"
    assert layer.base.weight.tolist() == [[5.0, -4.0], [2.0, -1.0]]
    assert layer.unmerge()
    assert layer.base.weight.tolist() == [[1.0, 0.0], [0.0, 1.0]]
    assert not layer.unmerge()
    assert layer(x).tolist() == [[-2.0, 1.0]]


def test_unmerge_restores_awkward_values_exactly():
    layer = LoRALinear(linear(5, 7), rank=2, alpha=3)
    nn.init.normal_(layer.lora_b, std=1e3)
    before = layer.base.weight.clone()
    layer.eval().merge()
    assert not torch.equal(layer.base.weight, before)
    layer.unmerge()
    assert torch.equal(layer.base.weight, before)


def test_a_non_square_layer_keeps_its_bias_shape_and_dtype():
    base = linear(5, 7, bias=[0.5] * 7)
    bias = base.bias.clone()
    layer = LoRALinear(base, rank=2, alpha=4)
    trainable = [p for p in layer.parameters() if p.requires_grad]
    assert sum(p.numel() for p in trainable) == 24
    x = torch.randn(2, 3, 5)
    y = layer(x)
    assert y.shape == (2, 3, 7)
    assert y.dtype == x.dtype
    assert torch.equal(y, base(x)), "B starts at zero, so the layer starts as the base"
    nn.init.normal_(layer.lora_b)
    layer(x).sum().backward()
    assert base.bias.grad is None
    assert torch.equal(base.bias, bias)
    merged = layer.eval()(x)
    layer.merge()
    assert torch.allclose(layer(x), merged, atol=1e-5)


def test_a_half_precision_base_keeps_its_dtype_and_trains_a_full_precision_adapter():
    layer = LoRALinear(linear(5, 7).to(torch.bfloat16), rank=2, alpha=4)
    assert layer.lora_a.dtype == torch.float32
    assert layer(torch.randn(3, 5, dtype=torch.bfloat16)).dtype == torch.bfloat16
    layer.eval().merge()
    assert layer.base.weight.dtype == torch.bfloat16


@pytest.mark.parametrize("rank", [0, -1])
def test_a_rank_must_be_positive(rank):
    with pytest.raises(ValueError, match="rank must be positive"):
        LoRALinear(linear(2, 2), rank=rank, alpha=2)


def test_merging_is_refused_while_training_and_training_while_merged():
    layer = rank_one()
    with pytest.raises(MergeError, match="call eval"):
        layer.merge()
    layer.eval().merge()
    with pytest.raises(MergeError, match="unmerge before training"):
        layer.train()


class Codes(nn.Linear):
    """Like a bitsandbytes layer: a subclass whose weight holds packed codes."""


def test_quantized_storage_is_never_merged():
    packed = linear(4, 4)
    packed.weight = nn.Parameter(torch.zeros(8, 1, dtype=torch.uint8), requires_grad=False)
    subclass = Codes(4, 4, bias=False)
    for base in (packed, subclass):
        layer = LoRALinear(linear(4, 4), rank=1, alpha=1)
        layer.base = base
        before = base.weight.clone()
        with pytest.raises(MergeError, match="quantized"):
            layer.eval().merge()
        assert torch.equal(base.weight, before)
        assert not layer.merged


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        for name, (inputs, outputs) in {
            "q_proj": (6, 8),
            "k_proj": (6, 4),
            "v_proj": (6, 4),
            "o_proj": (8, 6),
            "gate_proj": (6, 10),
            "up_proj": (6, 10),
            "down_proj": (10, 6),
        }.items():
            setattr(self, name, nn.Linear(inputs, outputs, bias=False))


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(11, 6)
        self.layers = nn.ModuleList([Block(), Block()])
        self.vision_tower = nn.ModuleDict({"block": Block()})
        self.lm_head = nn.Linear(6, 11, bias=False)


def test_the_injector_covers_the_language_layers_only():
    model = Toy()
    matches = inject(model, rank=2, alpha=4)
    assert len(matches) == 14
    assert {match.path for match in matches} == {f"layers.{i}.{t}" for i in (0, 1) for t in TARGETS}
    expected = 2 * 2 * (14 + 10 + 10 + 14 + 16 + 16 + 16)
    trainable = {n: p.numel() for n, p in model.named_parameters() if p.requires_grad}
    assert sum(trainable.values()) == expected
    assert all(".lora_" in name for name in trainable)
    assert isinstance(model.vision_tower["block"].q_proj, nn.Linear)


def test_the_injector_refuses_missing_repeated_and_wrapped_layers():
    model = Toy()
    model.layers[1].q_proj = model.layers[0].q_proj
    with pytest.raises(InjectionError, match="same layer"):
        find_targets(model)
    with pytest.raises(InjectionError, match="no layer is named"):
        find_targets(nn.Sequential(nn.Linear(2, 2)))
    partial = Toy()
    for layer in partial.layers:
        del layer.gate_proj
    with pytest.raises(InjectionError, match="gate_proj"):
        find_targets(partial)
    model = Toy()
    inject(model, rank=2, alpha=4)
    with pytest.raises(InjectionError, match="already has an adapter"):
        inject(model, rank=2, alpha=4)


def test_adapters_save_and_load_and_are_not_touched_by_a_merge():
    source, target = Toy(), Toy()
    for model in (source, target):
        inject(model, rank=2, alpha=4)
    for name, parameter in source.named_parameters():
        if ".lora_b" in name:
            nn.init.normal_(parameter)
    state = adapter_state(source)
    source.eval()
    assert merge_all(source) == 14
    assert all(torch.equal(value, adapter_state(source)[name]) for name, value in state.items())
    with pytest.raises(MergeError, match="unmerge before loading"):
        load_adapter_state(source, state)
    assert unmerge_all(source) == 14
    load_adapter_state(target, state)
    assert all(torch.equal(value, adapter_state(target)[name]) for name, value in state.items())
    incomplete = dict(list(state.items())[1:])
    with pytest.raises(InjectionError, match="covers other layers"):
        load_adapter_state(target, incomplete)
