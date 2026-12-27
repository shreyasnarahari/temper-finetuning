"""LoRA by hand: a frozen linear layer plus a trainable product of two small matrices."""

import math
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
# Vision and audio towers reuse the same projection names, so the path decides, not the name.
FROZEN_TOWERS = re.compile(r"(^|\.)(vision|audio|visual|multi_modal|embed_vision|embed_audio)")


class InjectionError(ValueError):
    """The model does not have the modules that an adapter was asked to cover."""


class MergeError(RuntimeError):
    """The adapter cannot be folded into this weight, or is folded in when it must not be."""


def lora_output(
    x: Tensor, weight: Tensor, bias: Tensor | None, a: Tensor, b: Tensor, scale: float
) -> Tensor:
    """linear(x, W, b) + scale * linear(linear(x, A), B). A is [r, in] and B is [out, r]."""
    residual = functional.linear(functional.linear(x, a), b)
    return functional.linear(x, weight, bias) + scale * residual


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")
        self.base = base.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        # The adapter keeps full precision when the frozen weight is stored in 16 or 4 bits.
        kind = base.weight.dtype if base.weight.dtype == torch.float64 else torch.float32
        place = {"dtype": kind, "device": base.weight.device}
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, **place))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, **place))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self._original: Tensor | None = None

    @property
    def merged(self) -> bool:
        return self._original is not None

    def forward(self, x: Tensor) -> Tensor:
        frozen = self.base(x)
        if self.merged:
            return frozen
        inner = functional.linear(self.dropout(x.to(self.lora_a.dtype)), self.lora_a)
        residual = functional.linear(inner, self.lora_b)
        return (frozen + self.scale * residual).to(frozen.dtype)

    def train(self, mode: bool = True) -> "LoRALinear":
        if mode and self.merged:
            raise MergeError("unmerge before training; a merged adapter receives no gradient")
        return super().train(mode)

    @torch.no_grad()
    def merge(self) -> bool:
        """Fold the adapter into the weight. A second call changes nothing and returns False."""
        if self.training:
            raise MergeError("merging is for evaluation; call eval() first")
        if self.merged:
            return False
        weight = self.base.weight
        # bitsandbytes and similar layers subclass nn.Linear but store codes instead of numbers.
        if type(self.base) is not nn.Linear or not weight.is_floating_point():
            raise MergeError(
                f"{type(self.base).__name__} with {weight.dtype} storage is quantized; merge into "
                "the original full-precision weight instead"
            )
        self._original = weight.detach().clone()
        delta = self.scale * (self.lora_b @ self.lora_a)
        weight.copy_((weight.to(delta.dtype) + delta).to(weight.dtype))
        return True

    @torch.no_grad()
    def unmerge(self) -> bool:
        """Put the saved weight back bit for bit. Subtracting the product would leave rounding."""
        if self._original is None:
            return False
        self.base.weight.copy_(self._original)
        self._original = None
        return True


@dataclass(frozen=True)
class Match:
    path: str
    in_features: int
    out_features: int

    def parameters(self, rank: int) -> int:
        return rank * (self.in_features + self.out_features)


def find_targets(model: nn.Module, targets: tuple[str, ...] = TARGETS) -> list[Match]:
    """Every linear layer an adapter would cover. Fails if any projection name is missing."""
    found: list[Match] = []
    owners: dict[int, str] = {}
    for path, module in model.named_modules(remove_duplicate=False):
        if path.rsplit(".", 1)[-1] not in targets or FROZEN_TOWERS.search(path):
            continue
        if isinstance(module, LoRALinear):
            raise InjectionError(f"{path} already has an adapter")
        if not isinstance(module, nn.Linear):
            raise InjectionError(f"{path} is a {type(module).__name__}, not a linear layer")
        if id(module) in owners:
            raise InjectionError(f"{path} and {owners[id(module)]} are the same layer")
        owners[id(module)] = path
        found.append(Match(path, module.in_features, module.out_features))
    missing = set(targets) - {match.path.rsplit(".", 1)[-1] for match in found}
    if missing:
        raise InjectionError(f"no layer is named {', '.join(sorted(missing))}")
    return found


def inject(
    model: nn.Module,
    rank: int,
    alpha: float,
    dropout: float = 0.0,
    targets: tuple[str, ...] = TARGETS,
) -> list[Match]:
    """Freeze the whole model, then wrap each target. Returns what was wrapped."""
    if rank <= 0:
        raise ValueError(f"rank must be positive, got {rank}")
    matches = find_targets(model, targets)
    model.requires_grad_(False)
    for match in matches:
        parent, _, name = match.path.rpartition(".")
        owner = model.get_submodule(parent)
        setattr(owner, name, LoRALinear(getattr(owner, name), rank, alpha, dropout))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    expected = sum(match.parameters(rank) for match in matches)
    if trainable != expected:
        raise InjectionError(f"{trainable} trainable parameters, expected {expected}")
    return matches


def adapters(model: nn.Module) -> Iterator[tuple[str, LoRALinear]]:
    for path, module in model.named_modules():
        if isinstance(module, LoRALinear):
            yield path, module


def merge_all(model: nn.Module) -> int:
    return sum(module.merge() for _, module in adapters(model))


def unmerge_all(model: nn.Module) -> int:
    return sum(module.unmerge() for _, module in adapters(model))


def adapter_state(model: nn.Module) -> dict[str, Tensor]:
    """Only A and B, named by module path. Correct whether or not the adapter is merged."""
    return {
        f"{path}.{name}": getattr(module, name).detach().cpu().clone()
        for path, module in adapters(model)
        for name in ("lora_a", "lora_b")
    }


@torch.no_grad()
def load_adapter_state(model: nn.Module, state: Mapping[str, Tensor]) -> None:
    targets = {
        f"{path}.{name}": getattr(module, name)
        for path, module in adapters(model)
        for name in ("lora_a", "lora_b")
    }
    if any(module.merged for _, module in adapters(model)):
        raise MergeError("unmerge before loading another adapter")
    if targets.keys() != state.keys():
        different = sorted(targets.keys() ^ state.keys())
        raise InjectionError(f"the saved adapter covers other layers, for example {different[0]}")
    for name, parameter in targets.items():
        if parameter.shape != state[name].shape:
            raise InjectionError(f"{name} has shape {tuple(state[name].shape)} in the saved file")
        parameter.copy_(state[name])
