"""The M3 comparison: one small model, 1,000 fixed rows, our LoRA and then PEFT's.

Both arms share the rows, their order, the starting adapter, the optimizer and this loop. Only the
code inside the adapted layers differs, so any gap between the curves comes from there.
"""

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt
from safetensors.torch import load_file, save_file
from temper_engine.dataset import FileEntry, file_sha256, ids_sha256, read_manifest, read_shard
from temper_sandbox.core.hashing import stable_hash
from torch import Tensor, nn

from ..data.collate import collate
from ..data.families import TextFamily
from ..data.masking import Example, build
from ..trace import index_updates, read_trace
from .dpo_loss import IGNORE, token_log_probs
from .lora import adapters, find_targets, inject
from .plot import curves

Implementation = Literal["scratch", "peft"]
IMPLEMENTATIONS: tuple[Implementation, ...] = ("scratch", "peft")


class CurveConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    families: Path = Path("configs/train/families.yaml")
    family: str
    repository: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    imports: Path
    imports_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    rows: PositiveInt
    dtype: Literal["bf16", "fp32"]
    rank: PositiveInt
    alpha: PositiveInt
    learning_rate: float = Field(gt=0)
    weight_decay: float = 0.01
    warmup_share: float = 0.03
    micro_batch: PositiveInt
    accumulation: PositiveInt
    context: PositiveInt
    seed: int = 3407

    @property
    def updates(self) -> int:
        return math.ceil(self.rows / (self.micro_batch * self.accumulation))


def load_curve(path: Path) -> CurveConfig:
    return CurveConfig.model_validate(yaml.safe_load(path.read_text("utf-8")))


def load_rows(
    config: CurveConfig, root: Path, family: TextFamily
) -> tuple[list[str], list[Example]]:
    """The rows that M2 fixed for this comparison, checked by digest and in their fixed order."""
    directory = root / config.imports
    if file_sha256(directory / "manifest.json") != config.imports_sha256:
        raise ValueError(f"{directory} is not the pinned import set")
    manifest = read_manifest(directory)
    chosen = directory / manifest["curve"]["path"]
    if file_sha256(chosen) != manifest["curve"]["sha256"]:
        raise ValueError(f"{chosen} differs from the manifest")
    wanted = {
        row["example_id"]: row["row_sha256"]
        for row in json.loads(chosen.read_text("utf-8"))["rows"][: config.rows]
    }
    found = {}
    for entry in map(FileEntry.model_validate, manifest["files"]):
        if entry.kind == "imports" and entry.source == "when2call":
            for record in read_shard(directory, entry):
                if record.example_id in wanted:
                    if record.lineage.row_sha256 != wanted[record.example_id]:
                        raise ValueError(f"{record.example_id} changed since it was chosen")
                    found[record.example_id] = build(family, record.messages, record.tools)
    examples = [found[name] for name in wanted]
    longest = max(len(example.input_ids) for example in examples)
    if len(examples) != config.rows or longest > config.context:
        raise ValueError(f"{len(examples)} rows, the longest with {longest} tokens")
    return list(wanted), examples


def starting_weights(paths: Sequence[tuple[str, int]], rank: int, seed: int) -> dict[str, Tensor]:
    """A for every layer, drawn on the CPU from the layer's own name. B starts at zero."""
    found = {}
    for path, inputs in paths:
        generator = torch.Generator().manual_seed(int(stable_hash([seed, path])[:15], 16))
        a = torch.empty(rank, inputs)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
        found[path] = a
    return found


def adapt(model: Any, config: CurveConfig, kind: Implementation) -> tuple[Any, dict[str, Any]]:
    """Wrap the model. Returns it with every trainable tensor under one name for both arms."""
    matches = find_targets(model)
    start = starting_weights([(m.path, m.in_features) for m in matches], config.rank, config.seed)
    named: dict[str, nn.Parameter] = {}
    if kind == "scratch":
        inject(model, config.rank, config.alpha)
        for path, module in adapters(model):
            named[f"{path}.a"], named[f"{path}.b"] = module.lora_a, module.lora_b
    else:
        from peft import LoraConfig, get_peft_model

        settings = LoraConfig(
            r=config.rank,
            lora_alpha=config.alpha,
            lora_dropout=0.0,
            target_modules=[match.path for match in matches],
            bias="none",
        )
        model = get_peft_model(model, settings)
        parameters = dict(model.named_parameters())
        for match in matches:
            for which in ("a", "b"):
                name = f"base_model.model.{match.path}.lora_{which.upper()}.default.weight"
                named[f"{match.path}.{which}"] = parameters[name]
    with torch.no_grad():
        for name, parameter in named.items():
            path, which = name.rsplit(".", 1)
            parameter.copy_(start[path]) if which == "a" else parameter.zero_()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable != sum(match.parameters(config.rank) for match in matches):
        raise ValueError(f"{kind}: {trainable} trainable parameters")
    return model, named


def supervised_loss(model: Any, batch: dict[str, Tensor]) -> Tensor:
    """Summed negative log-likelihood of the supervised tokens.

    Only positions that predict one are projected onto the vocabulary. With 128,000 entries and
    about 27 supervised tokens in a row of 490, everything else would be thrown away.
    """
    labels = batch["labels"]
    needed = (labels[:, 1:] != IGNORE).any(dim=0).nonzero().flatten()
    inputs = {name: batch[name] for name in ("input_ids", "attention_mask")}
    logits = model(**inputs, logits_to_keep=needed).logits
    # token_log_probs pairs logits at t with the label at t + 1, so shift the labels to match.
    targets = torch.cat([labels[:, :1], labels[:, needed + 1]], dim=1)
    values, _ = token_log_probs(torch.cat([logits, logits[:, -1:]], dim=1), targets)
    return -values.sum()


def _rate(update: int, config: CurveConfig) -> float:
    """Linear warmup, then cosine to zero. Written out so that both arms share it exactly."""
    warmup = math.ceil(config.warmup_share * config.updates)
    if update <= warmup:
        return config.learning_rate * update / warmup
    share = (update - 1 - warmup) / max(1, config.updates - warmup)
    return config.learning_rate * 0.5 * (1 + math.cos(math.pi * share))


def train(
    model: Any,
    config: CurveConfig,
    kind: Implementation,
    ids: Sequence[str],
    examples: Sequence[Example],
    pad: int,
    output: Path,
) -> None:
    """Write every raw loss and the gradients of the first update."""
    output.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    model, named = adapt(model, config, kind)
    model.train()
    optimizer = torch.optim.AdamW(
        list(named.values()),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        foreach=False,
    )
    size = config.micro_batch * config.accumulation
    with open(output / "trace.jsonl", "w", encoding="utf-8") as trace:
        for update in range(1, config.updates + 1):
            chosen = range((update - 1) * size, min(update * size, len(examples)))
            tokens = sum(examples[i].supervised for i in chosen)
            total = 0.0
            for first in range(chosen.start, chosen.stop, config.micro_batch):
                part = range(first, min(first + config.micro_batch, chosen.stop))
                batch = collate([vars(examples[i]) for i in part], pad)
                batch = {name: value.to(device) for name, value in batch.items()}
                loss = supervised_loss(model, batch) / tokens
                loss.backward()
                total += float(loss.detach())
            if update == 1:
                grads = {
                    name: p.grad.detach().cpu().contiguous()
                    for name, p in named.items()
                    if p.grad is not None
                }
                save_file(grads, output / "first_gradients.safetensors")
            rate = _rate(update, config)
            for group in optimizer.param_groups:
                group["lr"] = rate
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            row = {"update": update, "input_ids": [ids[i] for i in chosen], "lr": rate}
            trace.write(json.dumps({**row, "loss": total}, sort_keys=True) + "\n")
            trace.flush()


def compare_curves(
    scratch: Path, peft: Path, config: CurveConfig, threshold: float = 1e-3
) -> dict[str, Any]:
    """Measured differences only. They are not held to the CPU tolerance."""
    last = config.updates
    left = index_updates(read_trace(scratch / "trace.jsonl"), 1, last, "scratch")
    right = index_updates(read_trace(peft / "trace.jsonl"), 1, last, "peft")
    steps = range(1, last + 1)
    keys = ("input_ids", "lr")
    differing = [(s, key) for s in steps for key in keys if left[s][key] != right[s][key]]
    gaps = {step: abs(left[step]["loss"] - right[step]["loss"]) for step in steps}
    grads = [load_file(path / "first_gradients.safetensors") for path in (scratch, peft)]
    if grads[0].keys() != grads[1].keys():
        raise ValueError("the two arms trained different layers")
    errors = {name: float((grads[0][name] - grads[1][name]).abs().max()) for name in grads[0]}
    worst = max(errors, key=lambda name: errors[name])
    first = next((step for step in steps if gaps[step] > threshold), None)
    return {
        "name": config.name,
        "updates": last,
        "rows": config.rows,
        "order_sha256": ids_sha256([name for step in steps for name in left[step]["input_ids"]]),
        "first_differing_input": {"update": differing[0][0], "key": differing[0][1]}
        if differing
        else None,
        "loss_first": [left[1]["loss"], right[1]["loss"]],
        "loss_last": [left[last]["loss"], right[last]["loss"]],
        "max_loss_difference": max(gaps.values()),
        "max_loss_difference_update": max(gaps, key=lambda step: gaps[step]),
        "mean_loss_difference": sum(gaps.values()) / last,
        "threshold": threshold,
        "first_update_over_threshold": first,
        "first_input_ids_over_threshold": left[first]["input_ids"] if first else None,
        "first_gradients": {
            "layers": len(errors) // 2,
            "max_difference": errors[worst],
            "in": worst,
            "largest_gradient": max(float(value.abs().max()) for value in grads[1].values()),
        },
    }


def draw(directory: Path, config: CurveConfig) -> str:
    """The overlay of both arms from their raw traces."""
    losses = [
        [row["loss"] for row in read_trace(directory / name / "trace.jsonl")]
        for name in IMPLEMENTATIONS
    ]
    title = f"{config.name}: {config.rows} rows, two LoRA implementations"
    note = f"{config.repository}, rank {config.rank}, {config.dtype}, unsmoothed"
    return curves(title, note, *losses)
