"""Checks on the real card before a paid DPO or GRPO run. All of them must pass.

They use the run's own trainer, parent and data. Every trial starts from the parent adapter, and its
checkpoints are thrown away.
"""

import json
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from statistics import median
from typing import Any

import torch
from temper_engine.dataset import ids_sha256

from . import dpo, grpo
from .config import DpoConfig, GrpoConfig, RunConfig
from .models import inventory
from .parents import Loader, adapter_state
from .qualify import HEADROOM_BYTES, known_answer
from .scratch.dpo_loss import sequence_log_probs
from .store import LocalStore
from .trace import read_trace

SCORE_TOLERANCE = 0.02  # relative; bf16 sums over different batch shapes


def _memory(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"passed": True, "skipped": "no GPU, so memory was not measured"}
    reserved = max(row["peak_reserved_bytes"] for row in rows)
    free = torch.cuda.get_device_properties(0).total_memory - reserved
    found = {"peak_reserved_bytes": reserved, "headroom_bytes": free}
    return {"passed": free >= HEADROOM_BYTES, **found}


def _rewound(model: Any, matches: Any) -> Loader:
    """Loads nothing. Puts the adapter back to the parent's weights."""
    start = adapter_state(model)

    def load(config: RunConfig) -> tuple[Any, Any]:
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name in start:
                    parameter.copy_(start[name])
        return model, matches

    return load


def _trial(run: Callable[..., int], config: Any, data: Any, loader: Loader, **options: Any) -> Any:
    with tempfile.TemporaryDirectory(prefix="temper-qualify-") as scratch:
        output = Path(scratch) / "output"
        store = LocalStore(Path(scratch) / "store", "trial")
        run(
            config,
            data,
            store,
            loader=loader,
            attempt_id="q",
            output_dir=output,
            resume=False,
            **options,
        )
        panel = output / "panel.jsonl"
        lines = panel.read_text("utf-8").splitlines() if panel.exists() else []
        return read_trace(output / "trace.jsonl"), [json.loads(line) for line in lines]


def _finish(report: dict[str, Any], checks: dict[str, Any], output: Path) -> dict[str, Any]:
    report |= {"checks": checks, "passed": all(check["passed"] for check in checks.values())}
    output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (output / "qualify.json").write_text(text + "\n", "utf-8")
    return report


# DPO


def _pairs(data: dpo.PairSet, chosen: Sequence[int]) -> dpo.PairSet:
    ids = [data.ids[i] for i in chosen]
    examples = [data.examples[i] for i in chosen]
    return dpo.PairSet(
        ids, ids_sha256(ids), examples, [data.reasons[i] for i in chosen], data.family
    )


def _dpo_config(config: DpoConfig, rows: int, **changes: Any) -> DpoConfig:
    document = config.model_dump(mode="json") | {"branch": None} | changes
    document["data"] = {"path": str(config.data.path), "rows": rows, "order_sha256": None}
    return DpoConfig.model_validate(document)


def plain_scores(model: Any, data: dpo.PairSet, index: int) -> list[float]:
    """Both branches of one pair, with and without the adapter, from ordinary logits."""
    batch = dpo.collate_pairs(
        [dpo._row(data.examples[index], index)], data.family.token_id(data.family.spec.pad)
    )
    device = next(model.parameters()).device
    labels = batch["input_ids"].masked_fill(batch["completion_mask"] == 0, -100).to(device)
    inputs = {k: batch[k].to(device) for k in ("input_ids", "attention_mask")}
    with torch.no_grad():
        policy = sequence_log_probs(model(**inputs, use_cache=False).logits, labels)
        with model.disable_adapter():
            reference = sequence_log_probs(model(**inputs, use_cache=False).logits, labels)
    return [*policy.tolist(), *reference.tolist()]


def qualify_dpo(
    config: DpoConfig,
    data: dpo.PairSet,
    output: Path,
    loader: Loader,
    *,
    clean: int = 32,
    repeats: int = 8,
    learning_rate: float = 1e-4,
) -> dict[str, Any]:
    model, matches = loader(config)
    report: dict[str, Any] = {"run": config.run, "inventory": inventory(model, matches, config)}
    same = _rewound(model, matches)
    by_size = sorted(range(len(data.ids)), key=lambda i: data.examples[i].longest)
    model.eval()
    checks: dict[str, Any] = {"known_answer": known_answer(model, data.family)}
    short = by_size[:8]
    expected = {data.ids[i]: plain_scores(model, data, i) for i in short}

    # Nothing is learned here: the trainer's own scores of the first update are compared.
    names = ("policy_chosen", "policy_rejected", "reference_chosen", "reference_rejected")
    seen: dict[str, list[float]] = {}
    with tempfile.TemporaryDirectory(prefix="temper-qualify-") as scratch:
        settings = _dpo_config(config, len(short), accumulation=len(short), micro_batch=1)
        store = LocalStore(Path(scratch) / "store", "trial")
        options = {"attempt_id": "q", "output_dir": Path(scratch) / "o", "resume": False}
        dpo.run_dpo(settings, _pairs(data, short), store, loader=same, **options)
        for row in read_trace(Path(scratch) / "o" / "pairs.jsonl"):
            seen[row["pair_id"]] = [row[name] for name in names]
    error = max(
        abs(a - b) / max(1.0, abs(b))
        for name, values in expected.items()
        for a, b in zip(seen[name], values, strict=True)
    )
    checks["first_pairs"] = {"passed": error <= SCORE_TOLERANCE, "largest_relative_error": error}

    longest = by_size[::-1][: 2 * config.micro_batch * 2]
    settings = _dpo_config(config, len(longest), accumulation=2)
    rows, _ = _trial(dpo.run_dpo, settings, _pairs(data, longest), same)
    tokens = data.examples[longest[0]].longest
    checks["longest_pairs"] = {"longest_tokens": tokens, **_memory(rows)}

    few = by_size[: min(clean, len(by_size))]
    few = few[: len(few) // config.micro_batch * config.micro_batch]
    optimizer = config.optimizer.model_dump() | {"learning_rate": learning_rate}
    settings = _dpo_config(
        config,
        len(few) * repeats,
        accumulation=max(1, min(8, len(few)) // config.micro_batch),
        optimizer=optimizer,
        diagnostic={"pairs": len(few), "every": 10_000},
    )
    _, panel = _trial(dpo.run_dpo, settings, _pairs(data, few * repeats), same)
    checks["learns_a_few"] = {
        "passed": panel[-1]["accuracy"] >= 0.95 and panel[-1]["margin"] > panel[0]["margin"],
        "pairs": panel[-1]["pairs"],
        "accuracy": [panel[0]["accuracy"], panel[-1]["accuracy"]],
        "margin": [panel[0]["margin"], panel[-1]["margin"]],
    }

    count = min(len(data.ids), 4 * config.effective_batch) // config.micro_batch
    timed = _pairs(data, range(count * config.micro_batch))
    rows, _ = _trial(dpo.run_dpo, _dpo_config(config, len(timed.ids)), timed, same)
    typical = median(row["seconds"] for row in rows[1:] or rows)
    hours = round(typical * config.updates / 3600, 2)
    checks["pilot"] = {"passed": True, "seconds_per_update": typical, "projected_hours": hours}
    return _finish(report, checks, output)


# GRPO


def _grpo_config(config: GrpoConfig, updates: int, **changes: Any) -> GrpoConfig:
    document = config.model_dump(mode="json")
    document |= {"total_updates": updates, "milestone_updates": [], "review_every": updates}
    return GrpoConfig.model_validate(document | changes)


def qualify_grpo(
    config: GrpoConfig,
    data: grpo.PromptSet,
    output: Path,
    loader: Loader,
    *,
    scorer: grpo.Scorer | None = None,
    updates: int = 6,
) -> dict[str, Any]:
    model, matches = loader(config)
    report: dict[str, Any] = {"run": config.run, "inventory": inventory(model, matches, config)}
    same = _rewound(model, matches)
    model.eval()
    checks: dict[str, Any] = {"known_answer": known_answer(model, data.family)}
    scorer = scorer or grpo.sandbox_scorer(config, data.family)

    # Every completion as long as allowed and none cut off, on the longest prompts.
    size = config.prompts_per_update
    longest = sorted(data.rows, key=lambda name: -len(data.tokens[name]))[: max(size, 1)]
    part = grpo.PromptSet(
        {name: data.rows[name] for name in longest}, data.tokens, "full", data.family
    )

    def alternating(row: Any, text: str, truncated: bool) -> grpo.StepScore:
        """Mixed groups, whatever is written, so that a real gradient flows."""
        turn = calls[0] % 2
        calls[0] += 1
        found = scorer(row, text, truncated)
        parts = {**found.parts, "success": float(turn)}
        flags = {**found.flags, "success": bool(turn)}
        return grpo.StepScore(parts, flags, found.calls, found.steps, found.codes)

    calls = [0]
    everything = {"attempts": 2, "lowest": 1, "highest": 1, "screen": size, "passes": 1}
    settings = _grpo_config(config, 1, curriculum=everything)
    original = grpo.make_trainer

    def at_full_length(*args: Any, **kwargs: Any) -> Any:
        trainer = original(*args, **kwargs)
        limits = trainer.generation_config
        limits.min_new_tokens = config.completion_tokens - 1
        limits.forced_eos_token_id = grpo.end_tokens(data.family)[0]
        return trainer

    grpo.make_trainer = at_full_length
    try:
        rows, _ = _trial(grpo.run_grpo, settings, part, same, scorer=alternating)
    finally:
        grpo.make_trainer = original
    full = rows[0]["counted_tokens"] == config.effective_batch * config.completion_tokens
    memory = _memory(rows)
    checks["full_length_groups"] = {
        **memory,
        "passed": memory["passed"] and full and not rows[0]["skipped"],
        "counted_tokens": rows[0]["counted_tokens"],
        "longest_prompt": len(data.tokens[longest[0]]),
        "seconds": rows[0]["seconds"],
    }

    rows, _ = _trial(grpo.run_grpo, _grpo_config(config, updates), data, same, scorer=scorer)
    # The first update also pays for a screening.
    typical = median(row["seconds"] for row in rows[1:] or rows)
    screening = max(0.0, rows[0]["seconds"] - typical)
    rules = config.curriculum
    # With half of the screened prompts admitted, each screening lasts this many updates.
    lasts = max(1, rules.screen // 2 * rules.passes // size)
    total = config.updates * typical + config.updates / lasts * screening
    checks["pilot"] = {
        "passed": True,
        "seconds_per_update": typical,
        "seconds_per_screening": round(screening, 1),
        "completions_per_second": round(config.effective_batch / typical, 2) if typical else None,
        "step_success": [row["step_success"] for row in rows],
        "truncated": [row["truncated"] for row in rows],
        "projected_hours": round(total / 3600, 2),
    }
    model.eval()
    checks["known_answer_afterwards"] = known_answer(same(config)[0], data.family)
    return _finish(report, checks, output)
