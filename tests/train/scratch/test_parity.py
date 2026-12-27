# ruff: noqa: E402
"""The scratch modules against PEFT and TRL. Needs the parity group."""

import math

import pytest

pytest.importorskip("trl", reason="needs the parity group")
pytestmark = pytest.mark.trainer

import torch
from temper_train.scratch import parity
from temper_train.scratch.lora import adapters


def worst(rows):
    assert rows
    return max(row.error for row in rows)


@pytest.mark.parametrize("fixture", ["lora", "dpo", "grpo"])
def test_the_reference_agrees(fixture):
    rows = list(getattr(parity, f"{fixture}_rows")())
    required = {k: v for k, v in parity.REQUIRED.items() if k.startswith(fixture)}
    present = {(row.fixture, row.path) for row in rows}
    assert required
    assert all((name, path) in present for name, paths in required.items() for path in paths)
    assert [row for row in rows if not row.passed] == []


def test_a_gradient_starts_at_b_and_then_reaches_a():
    ids = torch.randint(3, parity.VOCABULARY, (2, 9), generator=torch.Generator().manual_seed(1))
    for nonzero in (False, True):
        ours, _ = parity.lora_twins(nonzero_b=nonzero)
        parity._forward_backward(ours, ids)
        for path, module in adapters(ours):
            assert bool(module.lora_a.grad.any()) is nonzero, path
            assert module.lora_b.grad.any(), path


@pytest.mark.parametrize("mistake", ["scale", "transposed_a", "skipped_layer"])
def test_the_comparison_notices_a_broken_adapter(mistake):
    """An error of exactly zero is only convincing if a wrong layer does not also give zero."""
    ours, theirs = parity.lora_twins(nonzero_b=True)
    path, module = next(iter(adapters(ours)))
    if mistake == "scale":
        module.scale *= 1.05
    elif mistake == "transposed_a":
        module.lora_a.data = module.lora_a.data.flip(1)
    else:
        parent, _, name = path.rpartition(".")
        setattr(ours.get_submodule(parent), name, module.base)
    ids = torch.randint(3, parity.VOCABULARY, (2, 9), generator=torch.Generator().manual_seed(1))
    left, right = ours(input_ids=ids).logits, theirs(input_ids=ids).logits
    assert not parity.measure("x", "x", "logits", left, right).passed


def test_a_report_fails_on_missing_and_non_finite_rows():
    good = [
        parity.Row(fixture, "x", path, 0.0)
        for fixture, paths in parity.REQUIRED.items()
        for path in paths
    ]
    assert parity.problems(good) == []
    assert "is missing" in parity.problems(good[1:])[0]
    for error in (math.nan, math.inf, 2e-3):
        broken = [*good, parity.Row("lora/zero_b", "x", "extra", error)]
        assert "differs by" in parity.problems(broken)[0]
    with pytest.raises(ValueError, match="against"):
        parity.measure("x", "x", "shape", torch.zeros(2, 1), torch.zeros(2))
