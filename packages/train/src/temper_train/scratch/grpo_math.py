"""GRPO by hand: group advantages, the clipped surrogate and DAPO's token normalization.

The conventions are those of TRL 1.19.0 with loss_type="dapo" and scale_rewards="group": sample
standard deviation (n - 1), 1e-4 added to it, and one division by all eligible tokens of the batch.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

STABILIZER = 1e-4
EPSILON_LOW, EPSILON_HIGH = 0.2, 0.28


def group_advantages(rewards: Tensor, group: int, stabilizer: float = STABILIZER) -> Tensor:
    """Rewards minus their group's mean, over the group's stabilized standard deviation."""
    if group < 2 or rewards.numel() % group:
        raise ValueError(f"{rewards.numel()} rewards do not form groups of {group}")
    if not rewards.isfinite().all():
        raise ValueError("a reward is not finite")
    grouped = rewards.view(-1, group)
    centered = grouped - grouped.mean(dim=1, keepdim=True)
    advantages = centered / (grouped.std(dim=1, keepdim=True, correction=1) + stabilizer)
    # The mean of equal floats can be off by a rounding error, which 1e-4 would magnify.
    constant = grouped.amax(dim=1, keepdim=True) == grouped.amin(dim=1, keepdim=True)
    return advantages.masked_fill(constant, 0.0).view(-1)


def token_ratios(current: Tensor, old: Tensor) -> Tensor:
    return torch.exp(current - old.detach())


def clipped_surrogate(
    ratios: Tensor, advantages: Tensor, low: float = EPSILON_LOW, high: float = EPSILON_HIGH
) -> Tensor:
    """The smaller of ratio * advantage and clipped ratio * advantage, before negation."""
    if advantages.dim() == ratios.dim() - 1:
        advantages = advantages.unsqueeze(-1)
    return torch.minimum(ratios * advantages, ratios.clamp(1 - low, 1 + high) * advantages)


def eligible(completion_mask: Tensor, truncated: Tensor | None = None) -> Tensor:
    """Completion tokens that count. A completion cut off at the length limit counts for nothing."""
    mask = completion_mask.bool()
    return mask if truncated is None else mask & ~truncated.bool().unsqueeze(-1)


@dataclass(frozen=True)
class GrpoResult:
    loss: Tensor | None
    tokens: int
    skipped: str | None = None


def dapo_loss(surrogate: Tensor, mask: Tensor, batch_tokens: int | None = None) -> GrpoResult:
    """Negated surrogate sum over the eligible tokens of the whole effective batch.

    Pass batch_tokens when `surrogate` is only one microbatch. The losses of all microbatches then
    add up to the loss of the full batch.
    """
    tokens = int(mask.sum()) if batch_tokens is None else batch_tokens
    if tokens == 0:
        return GrpoResult(None, 0, "every completion token is masked or truncated")
    return GrpoResult(-(surrogate * mask).sum() / tokens, tokens)
