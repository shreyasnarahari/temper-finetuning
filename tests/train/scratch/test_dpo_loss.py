"""The mask, the causal shift and the DPO values worked out by hand."""

import math

import pytest

pytest.importorskip("torch")

import torch
from temper_train.scratch.dpo_loss import (
    IGNORE,
    NothingScoredError,
    dpo_loss,
    sequence_log_probs,
    token_log_probs,
)

BOS, USER, A1, A2, TOOL, A3, EOS, PAD = range(8)
TOKENS = [BOS, USER, A1, A2, TOOL, A3, EOS, PAD]
FULL = torch.tensor([[IGNORE, IGNORE, A1, A2, IGNORE, A3, EOS, IGNORE]])
# The same sequence when A1 and A2 belong to the prompt that both branches share.
CONTINUATION = torch.tensor([[IGNORE, IGNORE, IGNORE, IGNORE, IGNORE, A3, EOS, IGNORE]])


def logits():
    return torch.randn(1, 8, 8, generator=torch.Generator().manual_seed(0))


@pytest.mark.parametrize(("labels", "positions"), [(FULL, [1, 2, 4, 5]), (CONTINUATION, [4, 5])])
def test_only_the_positions_that_predict_assistant_tokens_are_scored(labels, positions):
    values, scored = token_log_probs(logits(), labels)
    assert scored[0].nonzero().flatten().tolist() == positions
    expected = torch.log_softmax(logits()[0], dim=-1)
    for position in positions:
        assert values[0, position] == pytest.approx(
            float(expected[position, TOKENS[position + 1]]), abs=1e-6
        )
    assert values[0][~scored[0]].tolist() == [0.0] * (7 - len(positions))


def test_ignored_positions_cannot_move_the_loss_and_scored_ones_do():
    before = sequence_log_probs(logits(), CONTINUATION)
    changed = logits()
    changed[0, [0, 1, 2, 3, 6, 7]] += 1e4 * torch.randn(6, 8)
    assert torch.equal(sequence_log_probs(changed, CONTINUATION), before)
    changed = logits()
    changed[0, 4, A3] += 1.0
    assert sequence_log_probs(changed, CONTINUATION) > before


def test_a_row_without_scored_tokens_is_refused():
    labels = torch.cat([FULL, torch.full((1, 8), IGNORE)])
    with pytest.raises(NothingScoredError, match=r"rows \[1\]"):
        sequence_log_probs(logits().expand(2, 8, 8), labels)
    # A label at position 0 has no logits before it, so it does not count either.
    only_first = torch.full((1, 8), IGNORE)
    only_first[0, 0] = BOS
    with pytest.raises(NothingScoredError):
        sequence_log_probs(logits(), only_first)


def pair(chosen, rejected, beta=0.1):
    zero = torch.zeros(1)
    return dpo_loss(torch.tensor([chosen]), torch.tensor([rejected]), zero, zero, beta)


def test_values_worked_out_by_hand():
    same = pair(0.0, 0.0)
    assert float(same.margin) == 0.0
    assert float(same.loss) == pytest.approx(math.log(2), abs=1e-7)
    better = pair(2.0, -1.0)
    assert float(better.margin) == pytest.approx(0.3, abs=1e-6)
    assert float(better.loss) == pytest.approx(0.554355, abs=1e-6)
    assert float(pair(-1.0, 2.0).margin) == pytest.approx(-0.3, abs=1e-6)
    assert pair(2.5, -1.0).loss < better.loss


def test_the_reference_receives_no_gradient():
    values = [torch.zeros(2, requires_grad=True) for _ in range(4)]
    dpo_loss(*values, beta=0.1).loss.backward()
    assert values[0].grad is not None and values[1].grad is not None
    assert values[2].grad is None and values[3].grad is None
    assert values[0].grad.tolist() == pytest.approx([-0.025, -0.025])


@pytest.mark.parametrize("size", [1e3, 1e6])
def test_large_margins_stay_finite(size):
    good, bad = pair(size, -size, beta=1.0), pair(-size, size, beta=1.0)
    assert float(good.loss) == pytest.approx(0.0, abs=1e-6)
    assert float(bad.loss) == pytest.approx(2 * size, rel=1e-6)
    chosen = torch.tensor([-size], requires_grad=True)
    zero = torch.zeros(1)
    dpo_loss(chosen, torch.tensor([size]), zero, zero, beta=1.0).loss.backward()
    assert float(chosen.grad) == pytest.approx(-1.0)
