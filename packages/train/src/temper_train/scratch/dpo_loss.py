"""Token log-probabilities with a mask, and the sigmoid DPO loss built on them."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional

IGNORE = -100


class NothingScoredError(ValueError):
    """A sequence has no supervised token, so its log-probability would be a meaningless zero."""


def token_log_probs(logits: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
    """Log-probability of each label given the tokens before it, and which positions count.

    Takes [batch, time, vocabulary] and [batch, time]. Both results are [batch, time - 1], because
    the logits at position t predict the token at t + 1.
    """
    predicted, targets = logits[:, :-1], labels[:, 1:]
    scored = targets != IGNORE
    if predicted.dtype in (torch.float16, torch.bfloat16):
        predicted = predicted.float()
    # -100 is not a valid index. Any safe index works, because these positions are dropped below.
    safe = targets.masked_fill(~scored, 0)
    found = functional.log_softmax(predicted, dim=-1).gather(-1, safe.unsqueeze(-1)).squeeze(-1)
    return found.masked_fill(~scored, 0.0), scored


def sequence_log_probs(logits: Tensor, labels: Tensor) -> Tensor:
    """Sum over the supervised tokens of each row."""
    values, scored = token_log_probs(logits, labels)
    empty = (~scored.any(dim=1)).nonzero().flatten().tolist()
    if empty:
        raise NothingScoredError(f"rows {empty} have no scored token")
    return values.sum(dim=1)


@dataclass(frozen=True)
class DpoResult:
    loss: Tensor
    delta_chosen: Tensor
    delta_rejected: Tensor
    margin: Tensor  # beta * (delta_chosen - delta_rejected), one value per pair


def dpo_loss(
    policy_chosen: Tensor,
    policy_rejected: Tensor,
    reference_chosen: Tensor,
    reference_rejected: Tensor,
    beta: float,
) -> DpoResult:
    """Mean of -log sigmoid(margin). The reference is a constant and never receives a gradient."""
    delta_chosen = policy_chosen - reference_chosen.detach()
    delta_rejected = policy_rejected - reference_rejected.detach()
    margin = beta * (delta_chosen - delta_rejected)
    loss = -functional.logsigmoid(margin).mean()
    return DpoResult(loss, delta_chosen, delta_rejected, margin)
