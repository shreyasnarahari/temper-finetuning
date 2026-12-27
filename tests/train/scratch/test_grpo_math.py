"""Advantages, clipping and token normalization worked out by hand."""

import math

import pytest

pytest.importorskip("torch")

import torch
from temper_train.scratch.grpo_math import (
    clipped_surrogate,
    dapo_loss,
    eligible,
    group_advantages,
    token_ratios,
)


@pytest.mark.parametrize(
    ("ratio", "advantage", "expected"),
    [(1.50, 1, 1.28), (1.50, -1, -1.50), (0.60, 1, 0.60), (0.60, -1, -0.80), (1.10, -1, -1.10)],
)
def test_the_smaller_surrogate_wins(ratio, advantage, expected):
    ratios = token_ratios(torch.tensor([[math.log(ratio)]]), torch.zeros(1, 1))
    found = clipped_surrogate(ratios, torch.tensor([float(advantage)]))
    assert float(found) == pytest.approx(expected, abs=1e-6)


def test_tokens_are_weighted_equally_not_sequences():
    surrogate = torch.tensor([[1.0, 1.0, 1.0], [-1.0, 0.0, 0.0]])
    mask = torch.tensor([[1, 1, 1], [1, 0, 0]])
    assert float(dapo_loss(surrogate, mask).loss) == -0.5
    sequence_means = (surrogate * mask).sum(dim=1) / mask.sum(dim=1)
    assert float(-sequence_means.mean()) == 0.0, "averaging sequences gives another answer"


def test_a_truncated_completion_counts_for_nothing():
    surrogate = torch.tensor([[1.0, 1.0, 1.0], [-1.0, 0.0, 0.0]])
    mask = eligible(torch.tensor([[1, 1, 1], [1, 0, 0]]), truncated=torch.tensor([False, True]))
    result = dapo_loss(surrogate, mask)
    assert float(result.loss) == -1.0
    assert result.tokens == 3


def test_a_batch_without_eligible_tokens_is_skipped_with_a_reason():
    mask = eligible(torch.ones(2, 3), truncated=torch.tensor([True, True]))
    result = dapo_loss(torch.ones(2, 3), mask)
    assert result.loss is None
    assert "masked or truncated" in result.skipped


def test_microbatches_add_up_to_the_whole_batch():
    generator = torch.Generator().manual_seed(1)
    surrogate = torch.randn(8, 5, generator=generator)
    mask = torch.arange(5) < torch.randint(1, 6, (8, 1), generator=generator)
    whole = dapo_loss(surrogate, mask)
    parts = [
        dapo_loss(surrogate[i : i + 2], mask[i : i + 2], batch_tokens=whole.tokens).loss
        for i in range(0, 8, 2)
    ]
    assert float(sum(parts)) == pytest.approx(float(whole.loss), abs=1e-6)
    naive = [dapo_loss(surrogate[i : i + 2], mask[i : i + 2]).loss for i in range(0, 8, 2)]
    assert float(sum(naive)) / 4 != pytest.approx(float(whole.loss), abs=1e-3)


def test_advantages_use_the_sample_deviation_and_the_stabilizer():
    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0, -1.0, -3.0, -1.0, -3.0])
    found = group_advantages(rewards, 4)
    assert found[:4].tolist() == pytest.approx([0.75 / 0.5001, *[-0.25 / 0.5001] * 3], abs=1e-5)
    spread = math.sqrt(4 / 3) + 1e-4
    expected = [1 / spread, -1 / spread, 1 / spread, -1 / spread]
    assert found[4:].tolist() == pytest.approx(expected, abs=1e-5), "a negative mean is no problem"


def test_a_constant_group_has_exactly_zero_advantages():
    rewards = torch.tensor([0.1] * 8 + [0.4] * 8)
    assert group_advantages(rewards, 8).tolist() == [0.0] * 16


def test_bad_rewards_are_refused():
    with pytest.raises(ValueError, match="do not form groups"):
        group_advantages(torch.zeros(7), 4)
    with pytest.raises(ValueError, match="not finite"):
        group_advantages(torch.tensor([1.0, float("nan")]), 2)
