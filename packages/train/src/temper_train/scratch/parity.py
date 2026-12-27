"""Compare the scratch modules with PEFT and TRL on identical weights, tokens and masks.

The reference side is the real library: PEFT's own model, and TRL trainers that run real optimizer
updates. The scratch side computes the same numbers from the same model state. Needs the parity or
training environment. The tests and `temper-train parity` both use this file.
"""

import copy
import math
import tempfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from importlib import metadata
from typing import Any

import torch
from torch import Tensor, nn

from .dpo_loss import IGNORE, dpo_loss, sequence_log_probs, token_log_probs
from .grpo_math import (
    clipped_surrogate,
    dapo_loss,
    group_advantages,
    token_ratios,
)
from .lora import TARGETS, adapters, inject

TOLERANCE = 1e-3
VOCABULARY = 48
PAD, BOS, EOS = 0, 1, 2
BETA = 0.1


@dataclass(frozen=True)
class Row:
    fixture: str
    reference: str
    path: str
    error: float
    tolerance: float = TOLERANCE

    @property
    def passed(self) -> bool:
        return math.isfinite(self.error) and self.error <= self.tolerance


def measure(fixture: str, reference: str, path: str, ours: Any, theirs: Any) -> Row:
    """Largest absolute difference. Shapes must agree, so nothing is broadcast by accident."""
    left, right = torch.as_tensor(ours).detach(), torch.as_tensor(theirs).detach()
    if left.shape != right.shape:
        raise ValueError(f"{fixture} {path}: {tuple(left.shape)} against {tuple(right.shape)}")
    if not left.numel():
        raise ValueError(f"{fixture} {path}: nothing to compare")
    error = (left.double() - right.double()).abs()
    return Row(
        fixture, reference, path, float("nan") if error.isnan().any() else float(error.max())
    )


def _version(name: str) -> str:
    return f"{name} {metadata.version(name)}"


def tiny_model(seed: int = 0) -> nn.Module:
    """Two decoder layers in which no projection is square by accident."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=VOCABULARY,
        hidden_size=24,
        intermediate_size=40,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        attention_dropout=0.0,
        pad_token_id=PAD,
        bos_token_id=BOS,
        eos_token_id=EOS,
    )
    return LlamaForCausalLM(config).to(torch.float32)


# LoRA against PEFT


def peft_name(path: str, which: str) -> str:
    return f"base_model.model.{path}.lora_{which.upper()}.default.weight"


def lora_twins(rank: int = 4, alpha: int = 8, nonzero_b: bool = False) -> tuple[Any, Any]:
    """The same frozen weights, A and B in our injected model and in a PEFT model."""
    from peft import LoraConfig, get_peft_model

    ours = tiny_model()
    theirs = copy.deepcopy(ours)
    torch.manual_seed(1)
    inject(ours, rank, alpha)
    settings = LoraConfig(
        r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=list(TARGETS), bias="none"
    )
    theirs = get_peft_model(theirs, settings)
    parameters = dict(theirs.named_parameters())
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for path, module in adapters(ours):
            if nonzero_b:
                module.lora_b.copy_(0.1 * torch.randn(module.lora_b.shape, generator=generator))
            parameters[peft_name(path, "a")].copy_(module.lora_a)
            parameters[peft_name(path, "b")].copy_(module.lora_b)
    return ours, theirs


def _forward_backward(model: Any, ids: Tensor) -> dict[str, Tensor]:
    embedded = model.get_input_embeddings()(ids).detach().requires_grad_(True)
    output = model(inputs_embeds=embedded, labels=ids)
    output.loss.backward()
    assert embedded.grad is not None
    return {"logits": output.logits, "loss": output.loss, "input_gradient": embedded.grad}


def lora_rows() -> Iterator[Row]:
    reference = _version("peft")
    ids = torch.randint(3, VOCABULARY, (3, 11), generator=torch.Generator().manual_seed(3))
    for fixture, nonzero in (("lora/zero_b", False), ("lora/nonzero_b", True)):
        ours, theirs = lora_twins(nonzero_b=nonzero)
        optimizers = [
            torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
            for model in (ours, theirs)
        ]
        parameters = dict(theirs.named_parameters())
        for moment in ("before", "after"):
            left, right = _forward_backward(ours, ids), _forward_backward(theirs, ids)
            for name in left:
                yield measure(fixture, reference, f"{moment}/{name}", left[name], right[name])
            for path, module in adapters(ours):
                for which, parameter in (("a", module.lora_a), ("b", module.lora_b)):
                    other = parameters[peft_name(path, which)]
                    label = f"{moment}/{path}.lora_{which}"
                    yield measure(fixture, reference, f"{label}.grad", parameter.grad, other.grad)
                    yield measure(fixture, reference, label, parameter, other)
            for model in (ours, theirs):
                stray = [n for n, p in model.named_parameters() if p.grad is not None]
                if any("lora_" not in name for name in stray):
                    raise AssertionError(f"a frozen weight received a gradient: {stray}")
            for optimizer in optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)


# DPO against DPOTrainer

Part = tuple[list[int], bool]  # tokens, and whether the assistant wrote them


@dataclass(frozen=True)
class Pair:
    name: str
    prompt: list[int]
    chosen: list[Part]
    rejected: list[Part]


# Token 9 opens a tool result and 10 closes it. Both belong to the environment.
PAIRS = (
    Pair("equal lengths", [1, 11, 12], [([20, 21, 2], True)], [([22, 23, 2], True)]),
    Pair("padding", [1, 11], [([20, 21, 24, 25, 26, 2], True)], [([22, 2], True)]),
    Pair("one token", [1, 13, 14, 15], [([2], True)], [([30], True)]),
    Pair(
        "tool results",
        [1, 11, 16],
        [([31, 32], True), ([9, 40, 41, 10], False), ([33, 2], True)],
        [([31, 34], True), ([9, 42, 10], False), ([35, 36, 2], True)],
    ),
    Pair(
        "three assistant turns",
        [1, 17],
        [([31], True), ([9, 40, 10], False), ([32], True), ([9, 43, 10], False), ([2], True)],
        [([31], True), ([9, 40, 10], False), ([37, 38, 2], True)],
    ),
    Pair(
        "clarification against a call",
        [1, 18, 19],
        [([27, 28, 29, 2], True)],
        [([31, 32], True), ([9, 44, 45, 10], False), ([2], True)],
    ),
    Pair("only the last token differs", [1, 11], [([20, 21, 2], True)], [([20, 21, 39], True)]),
    Pair("long prompt", [1, *range(11, 27)], [([20, 2], True)], [([28, 29, 30, 2], True)]),
)


def pair_batch(pairs: tuple[Pair, ...] = PAIRS) -> tuple[Tensor, Tensor, Tensor]:
    """Input IDs, attention mask and labels. All chosen rows come first, then all rejected."""
    rows = []
    for branch in ("chosen", "rejected"):
        for pair in pairs:
            parts: list[Part] = [(pair.prompt, False), *getattr(pair, branch)]
            ids = [token for tokens, _ in parts for token in tokens]
            labels = [t if scored else IGNORE for tokens, scored in parts for t in tokens]
            rows.append((ids, labels))
    width = max(len(ids) for ids, _ in rows)
    ids = torch.tensor([ids + [PAD] * (width - len(ids)) for ids, _ in rows])
    labels = torch.tensor([labels + [IGNORE] * (width - len(labels)) for _, labels in rows])
    attention = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in rows])
    return ids, attention, labels


def toy_tokenizer() -> Any:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    words = {"<pad>": PAD, "<bos>": BOS, "<eos>": EOS}
    words |= {f"w{index}": index for index in range(3, VOCABULARY)}
    tokenizer = Tokenizer(WordLevel(words, unk_token="<pad>"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", bos_token="<bos>", eos_token="<eos>"
    )


def _trainable(model: nn.Module) -> dict[str, nn.Parameter]:
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def _logged(trainer: Any, key: str) -> list[float]:
    return [entry[key] for entry in trainer.state.log_history if key in entry]


def dpo_rows(updates: int = 2) -> Iterator[Row]:
    """Train DPOTrainer on the eight pairs and recompute every number beside it."""
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import DPOConfig, DPOTrainer

    fixture, reference = "dpo/eight_pairs", _version("trl")
    ids, attention, labels = pair_batch()
    # TRL's own collator scores every token after the prompt, tool results included. The mask is
    # therefore supplied here, exactly as M5 will have to do.
    batch = {
        "input_ids": ids,
        "attention_mask": attention,
        "completion_mask": (labels != IGNORE).long(),
    }
    _, model = lora_twins(nonzero_b=True)
    frozen = copy.deepcopy(model).eval().requires_grad_(False)
    rows: list[Row] = []
    calls: list[dict[str, Any]] = []
    expected: dict[str, Any] = {}

    class Gradients(TrainerCallback):
        def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            step = state.global_step + 1
            for name, parameter in _trainable(kwargs["model"]).items():
                path = f"update_{step}/{name}.grad"
                rows.append(
                    measure(fixture, reference, path, expected["grads"][name], parameter.grad)
                )

    with tempfile.TemporaryDirectory() as scratch:
        trainer = DPOTrainer(
            model=model,
            args=DPOConfig(
                output_dir=scratch,
                loss_type=["sigmoid"],
                beta=BETA,
                max_steps=updates,
                per_device_train_batch_size=len(PAIRS),
                learning_rate=5e-2,
                max_grad_norm=0.0,
                logging_steps=1,
                save_strategy="no",
                report_to=[],
                use_cpu=True,
                bf16=False,
                gradient_checkpointing=False,
                remove_unused_columns=False,
                disable_tqdm=True,
            ),
            data_collator=lambda examples: {key: value.clone() for key, value in batch.items()},
            train_dataset=Dataset.from_list(
                [{"prompt": "w11", "chosen": " w20", "rejected": " w21"}] * len(PAIRS)
            ),
            processing_class=toy_tokenizer(),
            callbacks=[Gradients()],
        )
        # TRL copied the adapter as its reference. Move the policy away from it, so that the first
        # margin is not zero.
        generator = torch.Generator().manual_seed(4)
        with torch.no_grad():
            for parameter in _trainable(trainer.model).values():
                parameter.add_(0.05 * torch.randn(parameter.shape, generator=generator))

        inner = trainer.model.get_base_model()
        fused = inner.forward

        def record(*args: Any, **kwargs: Any) -> Any:
            output = fused(*args, **kwargs)
            if kwargs.get("fused_lm_head"):
                calls.append({"labels": kwargs["labels"], "log_probs": output.log_probs})
            return output

        inner.forward = record
        original = trainer._compute_loss

        def beside(model: Any, inputs: Any, return_outputs: bool) -> Any:
            step = trainer.state.global_step + 1
            logits = model(input_ids=ids, attention_mask=attention).logits
            with torch.no_grad():
                before = frozen(input_ids=ids, attention_mask=attention).logits
            policy, fixed = sequence_log_probs(logits, labels), sequence_log_probs(before, labels)
            result = dpo_loss(*policy.chunk(2), *fixed.chunk(2), beta=BETA)
            named = _trainable(model)
            grads = torch.autograd.grad(result.loss, list(named.values()))
            expected.update(grads=dict(zip(named, grads, strict=True)))

            calls.clear()
            loss = original(model, inputs, return_outputs)
            seen, seen_reference = calls
            for label, call, mine in (
                ("policy", seen, token_log_probs(logits, labels)),
                ("reference", seen_reference, token_log_probs(before, labels)),
            ):
                if not torch.equal(call["labels"][:, 1:] != IGNORE, mine[1]):
                    raise AssertionError(f"DPOTrainer scored other tokens for the {label}")
                theirs = call["log_probs"]
                path = f"update_{step}/{label}_token_logps"
                rows.append(measure(fixture, reference, path, mine[0], theirs))
                total = mine[0].sum(dim=1)
                path = f"update_{step}/{label}_sequence_logps"
                rows.append(measure(fixture, reference, path, total, theirs.sum(dim=1)))
            rows.append(measure(fixture, reference, f"update_{step}/loss", result.loss, loss))
            expected[f"margin_{step}"] = float(result.margin.detach().mean())
            expected[f"rewards_{step}"] = (
                float(BETA * result.delta_chosen.detach().mean()),
                float(BETA * result.delta_rejected.detach().mean()),
            )
            return loss

        trainer._compute_loss = beside
        trainer.train()
    yield from rows
    for index in range(updates):
        step, (chosen, rejected) = index + 1, expected[f"rewards_{index + 1}"]
        for key, value in (
            ("rewards/chosen", chosen),
            ("rewards/rejected", rejected),
            ("rewards/margins", expected[f"margin_{step}"]),
        ):
            logged = _logged(trainer, key)[index]
            yield measure(fixture, reference, f"update_{step}/logged {key}", value, logged)


# GRPO against GRPOTrainer

GROUP, PROMPTS = 8, 2
CONVENTIONS = {
    "loss_type": "dapo",
    "scale_rewards": "group",
    "standard_deviation": "sample, n - 1",
    "stabilizer": 1e-4,
    "epsilon": 0.2,
    "epsilon_high": 0.28,
    "clip_interval": [0.8, 1.28],
    "mask_truncated_completions": True,
    "normalizer": "eligible completion tokens of the whole effective batch",
    "beta": 0.0,
}


def _scripted_rewards(call: int) -> list[float]:
    """First batch: two uneven groups, one with a negative mean. Second: one group is constant."""
    if call == 0:
        return [
            1.0,
            0.0,
            0.0,
            0.5,
            1.0,
            0.2,
            0.0,
            0.1,
            -1.0,
            -0.5,
            -0.9,
            -0.1,
            -0.7,
            0.3,
            -1.0,
            -0.2,
        ]
    return [0.4] * GROUP + [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def grpo_rows(updates: int = 4, microbatches: int = 4) -> Iterator[Row]:
    """Two updates per batch of completions, so that the second one has ratios away from 1."""
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    fixture, reference = "grpo/two_prompts", _version("trl")
    rows: list[Row] = []
    window: dict[str, Any] = {"loss": 0.0, "grads": {}, "inputs": []}
    summary = {"high": 0, "low": 0, "inside": 0, "truncated": 0, "constant": 0, "losses": []}
    batches = 0

    def reward(completions: list[str], **kwargs: Any) -> list[float]:
        return _scripted_rewards(batches)

    class Gradients(TrainerCallback):
        def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            step, named = state.global_step + 1, _trainable(kwargs["model"])
            whole = _whole_batch(kwargs["model"], window["inputs"])
            for name, parameter in named.items():
                path = f"update_{step}/{name}.grad"
                summed = window["grads"][name]
                rows.append(measure(fixture, reference, path, summed, parameter.grad))
                path = f"update_{step}/undivided batch/{name}.grad"
                rows.append(measure(fixture, reference, path, whole[name], parameter.grad))
            summary["losses"].append(window["loss"])
            window.update(loss=0.0, grads={}, inputs=[])

    def surrogate(model: Any, inputs: Any) -> tuple[Tensor, Tensor, Tensor]:
        ids = torch.cat([inputs["prompt_ids"], inputs["completion_ids"]], dim=1)
        attention = torch.cat([inputs["prompt_mask"], inputs["completion_mask"]], dim=1)
        labels = ids.masked_fill(attention == 0, IGNORE)
        labels[:, : inputs["prompt_ids"].shape[1]] = IGNORE
        logits = model(input_ids=ids, attention_mask=attention).logits
        current = token_log_probs(logits, labels)[0][:, -inputs["completion_ids"].shape[1] :]
        ratios = token_ratios(current, inputs["old_per_token_logps"])
        return clipped_surrogate(ratios, inputs["advantages"]), ratios, current

    def _whole_batch(model: Any, parts: list[Any]) -> dict[str, Tensor]:
        joined = {key: torch.cat([part[key] for part in parts]) for key in KEYS}
        objective, _, _ = surrogate(model, joined)
        result = dapo_loss(objective, joined["completion_mask"])
        named = _trainable(model)
        assert result.loss is not None
        grads = torch.autograd.grad(result.loss, list(named.values()))
        return dict(zip(named, grads, strict=True))

    KEYS = (
        "prompt_ids",
        "prompt_mask",
        "completion_ids",
        "completion_mask",
        "advantages",
        "old_per_token_logps",
    )
    model = tiny_model(5)
    with torch.no_grad():  # end about one completion in three before the limit
        model.lm_head.weight.mul_(0.5)
    with tempfile.TemporaryDirectory() as scratch:
        trainer = GRPOTrainer(
            model=model,
            reward_funcs=reward,
            args=GRPOConfig(
                output_dir=scratch,
                loss_type="dapo",
                scale_rewards="group",
                epsilon=0.2,
                epsilon_high=0.28,
                beta=0.0,
                mask_truncated_completions=True,
                num_generations=GROUP,
                num_iterations=2,
                per_device_train_batch_size=GROUP * PROMPTS // microbatches,
                gradient_accumulation_steps=microbatches,
                max_completion_length=24,
                max_steps=updates,
                learning_rate=3e-2,
                max_grad_norm=0.0,
                logging_steps=1,
                save_strategy="no",
                report_to=[],
                use_cpu=True,
                bf16=False,
                gradient_checkpointing=False,
                disable_tqdm=True,
                shuffle_dataset=False,
                seed=7,
            ),
            train_dataset=Dataset.from_list([{"prompt": "w5 w6 w7"}, {"prompt": "w8 w9"}]),
            processing_class=toy_tokenizer(),
            callbacks=[Gradients()],
        )
        generate, original = trainer._generate_and_score_completions, trainer._compute_loss

        def generated(inputs: Any) -> Any:
            nonlocal batches
            output = generate(inputs)
            rewards = torch.tensor(_scripted_rewards(batches))
            ours = group_advantages(rewards, GROUP)
            path = f"batch_{batches + 1}/advantages"
            rows.append(measure(fixture, reference, path, ours, output["advantages"]))
            summary["constant"] += int((ours.view(-1, GROUP) == 0).all(dim=1).sum())
            summary["truncated"] += int((output["completion_mask"].sum(dim=1) == 0).sum())
            batches += 1
            return output

        def beside(model: Any, inputs: Any) -> Any:
            step = trainer.state.global_step + 1
            part = len(window["inputs"])
            objective, ratios, _ = surrogate(model, inputs)
            mask = inputs["completion_mask"]
            tokens = int(inputs["num_items_in_batch"])
            result = dapo_loss(objective, mask, batch_tokens=tokens)
            assert result.loss is not None
            named = _trainable(model)
            grads = torch.autograd.grad(result.loss, list(named.values()))
            for name, grad in zip(named, grads, strict=True):
                window["grads"][name] = window["grads"].get(name, 0.0) + grad
            window["loss"] += float(result.loss.detach())
            window["inputs"].append(inputs)
            counted = ratios.detach()[mask.bool()]
            summary["high"] += int((counted > 1.28).sum())
            summary["low"] += int((counted < 0.8).sum())
            summary["inside"] += int(((counted >= 0.8) & (counted <= 1.28)).sum())
            loss = original(model, inputs)
            path = f"update_{step}/microbatch_{part + 1}/loss"
            rows.append(measure(fixture, reference, path, result.loss, loss))
            return loss

        trainer._generate_and_score_completions = generated
        trainer._compute_loss = beside
        trainer.train()
    yield from rows
    for index, ours in enumerate(summary["losses"]):
        logged = _logged(trainer, "loss")[index]
        yield measure(fixture, reference, f"update_{index + 1}/logged loss", ours, logged)
    absent = [
        name for name in ("high", "low", "inside", "truncated", "constant") if not summary[name]
    ]
    if absent:
        raise AssertionError(f"the GRPO fixture no longer covers {absent}: {summary}")


# The report

REQUIRED = {
    "lora/zero_b": ("before/logits", "before/loss", "before/input_gradient", "after/logits"),
    "lora/nonzero_b": ("before/logits", "before/loss", "before/input_gradient", "after/logits"),
    "dpo/eight_pairs": (
        "update_1/policy_token_logps",
        "update_1/reference_sequence_logps",
        "update_1/loss",
        "update_1/logged rewards/margins",
        "update_2/loss",
    ),
    "grpo/two_prompts": (
        "batch_1/advantages",
        "batch_2/advantages",
        "update_1/logged loss",
        "update_2/logged loss",
    ),
}


def problems(rows: list[Row]) -> list[str]:
    """Missing, non-finite and too large comparisons. A report with any of these fails."""
    present = {(row.fixture, row.path) for row in rows}
    found = [
        f"{fixture} {path} is missing"
        for fixture, paths in REQUIRED.items()
        for path in paths
        if (fixture, path) not in present
    ]
    return found + [
        f"{row.fixture} {row.path} differs by {row.error}, allowed {row.tolerance}"
        for row in rows
        if not row.passed
    ]


def run() -> list[Row]:
    return [*lora_rows(), *dpo_rows(), *grpo_rows()]


def report(rows: list[Row]) -> dict[str, Any]:
    worst: dict[str, float] = {}
    for row in rows:
        worst[row.fixture] = max(worst.get(row.fixture, 0.0), row.error)
    return {
        "passed": not problems(rows),
        "worst": worst,
        "versions": {
            name: metadata.version(name) for name in ("torch", "transformers", "peft", "trl")
        },
        "grpo_conventions": CONVENTIONS,
        "rows": [{**asdict(row), "status": "pass" if row.passed else "fail"} for row in rows],
    }
