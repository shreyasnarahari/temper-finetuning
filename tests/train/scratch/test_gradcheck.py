"""Finite differences in double precision. Separate from the comparison with PEFT and TRL."""

import pytest

pytest.importorskip("torch")

import torch
from temper_train.scratch.dpo_loss import IGNORE, dpo_loss, sequence_log_probs
from temper_train.scratch.grpo_math import clipped_surrogate, dapo_loss, token_ratios
from temper_train.scratch.lora import lora_output
from torch.autograd import gradcheck

GENERATOR = torch.Generator()


def draw(*shape, seed, grad=True):
    values = torch.randn(*shape, dtype=torch.float64, generator=GENERATOR.manual_seed(seed))
    return values.requires_grad_(grad)


def check(objective, arguments):
    """Say which objective, shapes and dtype failed, since gradcheck alone does not."""
    try:
        assert gradcheck(objective, arguments, eps=1e-6, atol=1e-6)
    except Exception as error:
        shapes = [(tuple(a.shape), str(a.dtype)) for a in arguments]
        raise AssertionError(f"{objective.__name__} on {shapes}: {error}") from error


W1, W2 = draw(4, 3, seed=1, grad=False), draw(5, 4, seed=2, grad=False)
BIAS = draw(4, seed=3, grad=False)
SCALE = 1.5


def network(x, a1, b1, a2, b2):
    hidden = torch.tanh(lora_output(x, W1, BIAS, a1, b1, SCALE))
    return lora_output(hidden, W2, None, a2, b2, SCALE)


def weights(offset=0):
    shapes = ((2, 3), (4, 2), (2, 4), (5, 2))
    return [draw(*shape, seed=10 + offset + i) for i, shape in enumerate(shapes)]


def test_two_lora_layers():
    x = draw(3, 3, seed=4)

    def summed_square(x, a1, b1, a2, b2):
        return (network(x, a1, b1, a2, b2) ** 2).sum()

    check(summed_square, (x, *weights()))


def test_dpo_through_the_network_with_a_fixed_reference():
    inputs = draw(4, 6, 3, seed=5, grad=False)
    labels = torch.randint(0, 5, (4, 6), generator=torch.Generator().manual_seed(6))
    labels[:, :2] = IGNORE
    labels[1, 4] = IGNORE
    labels[3, 5] = IGNORE
    with torch.no_grad():
        reference = sequence_log_probs(network(inputs, *weights(100)), labels)

    def masked_dpo(a1, b1, a2, b2):
        policy = sequence_log_probs(network(inputs, a1, b1, a2, b2), labels)
        return dpo_loss(*policy.chunk(2), *reference.chunk(2), beta=0.1).loss

    check(masked_dpo, tuple(weights()))


def test_the_clipped_surrogate_away_from_its_corners():
    old = draw(2, 4, seed=7, grad=False)
    # Ratios of about 0.6, 0.9, 1.1 and 1.5: outside and inside the interval on both sides.
    current = (old + torch.tensor([0.6, 0.9, 1.1, 1.5], dtype=torch.float64).log()).requires_grad_()
    advantages = torch.tensor([1.0, -1.0], dtype=torch.float64)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]])

    def clipped_dapo(current):
        surrogate = clipped_surrogate(token_ratios(current, old), advantages)
        return dapo_loss(surrogate, mask).loss

    check(clipped_dapo, (current,))
