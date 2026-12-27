"""Checks on the real card before a paid run: does it fit, and does it learn what we think it does?

Every check trains or runs the model that the real run would use. A run may start only when all of
them pass.
"""

import copy
import json
import tempfile
from collections.abc import Sequence
from pathlib import Path
from statistics import median
from typing import Any

import torch
from temper_engine.dataset import ids_sha256
from temper_engine.parsers import parse_reply
from temper_sandbox.core.errors import MalformedReplyError
from temper_sandbox.core.records import Message

from .config import SftConfig
from .data.families import TextFamily
from .data.render import inference_prompt
from .models import inventory, load_model
from .sft import Loader, TrainingData, run_sft
from .store import LocalStore
from .trace import read_trace

HEADROOM_BYTES = 4 * 1024**3
KNOWN = ("What is 2 + 2? Reply with the number only.", "4")


def _generate(model: Any, family: TextFamily, prompt: list[int], limit: int, cache: bool) -> str:
    ends = [family.token_id(token) for token in (*family.spec.terminators, family.spec.eos)]
    ids = torch.tensor([prompt], device=next(model.parameters()).device)
    with torch.no_grad():
        output = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=limit,
            do_sample=False,
            use_cache=cache,
            eos_token_id=ends,
            pad_token_id=family.token_id(family.spec.pad),
        )
    return family.tokenizer.decode(output[0, len(prompt) :].tolist(), skip_special_tokens=False)


def known_answer(model: Any, family: TextFamily) -> dict[str, Any]:
    """A loader or cache mistake turns text into noise, which this shows before any training."""
    question, expected = KNOWN
    text = inference_prompt(family, [Message(role="user", content=question)], ())
    prompt = family.tokenizer.encode(text, add_special_tokens=False).ids
    replies = {str(cache): _generate(model, family, prompt, 16, cache) for cache in (True, False)}
    passed = all(expected in reply for reply in replies.values())
    return {"passed": passed, "expected": expected, "replies_by_cache": replies}


def cache_independence(model: Any, data: TrainingData) -> dict[str, Any]:
    """E4B shares keys and values between layers. The trainer turns the cache off, so the logits
    must not depend on it."""
    shortest = min(data.examples, key=lambda example: len(example.input_ids))
    ids = torch.tensor([shortest.input_ids], device=next(model.parameters()).device)
    with torch.no_grad():
        left, right = (model(input_ids=ids, use_cache=cache).logits for cache in (True, False))
    error = float((left.float() - right.float()).abs().max())
    return {"passed": error <= 1e-3, "max_logit_difference": error}


def _part(data: TrainingData, chosen: Sequence[int]) -> TrainingData:
    ids = [data.ids[i] for i in chosen]
    return TrainingData(ids, ids_sha256(ids), [data.examples[i] for i in chosen], data.family)


def _trial(
    config: SftConfig, data: TrainingData, loader: Loader, **changes: Any
) -> list[dict[str, Any]]:
    """The real training loop on a few rows, with its checkpoints thrown away afterwards."""
    document = config.model_dump(mode="json") | {"milestone_rows": [], "dev_rows": []} | changes
    document["data"] |= {"rows": len(data.ids), "order_sha256": None}
    settings = SftConfig.model_validate(document)
    with tempfile.TemporaryDirectory(prefix="temper-qualify-") as scratch:
        output = Path(scratch) / "output"
        store = LocalStore(Path(scratch) / "store", "trial")
        run_sft(
            settings, data, store, attempt_id="q", output_dir=output, resume=False, loader=loader
        )
        return read_trace(output / "trace.jsonl")


def longest_rows(config: SftConfig, data: TrainingData, loader: Loader) -> dict[str, Any]:
    """Two whole updates on the longest rows. The second one runs with optimizer state in place."""
    order = sorted(range(len(data.ids)), key=lambda i: -len(data.examples[i].input_ids))
    chosen = order[: 2 * config.effective_batch]
    rows = _trial(config, _part(data, chosen), loader, epochs=1)
    report: dict[str, Any] = {
        "longest_tokens": len(data.examples[order[0]].input_ids),
        "seconds_per_update": [row["seconds"] for row in rows],
    }
    if not torch.cuda.is_available():
        return report | {"passed": True, "skipped": "no GPU, so memory was not measured"}
    reserved = max(row["peak_reserved_bytes"] for row in rows)
    total = torch.cuda.get_device_properties(0).total_memory
    return report | {
        "passed": total - reserved >= HEADROOM_BYTES,
        "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in rows),
        "peak_reserved_bytes": reserved,
        "headroom_bytes": total - reserved,
    }


def _essence(message: Message) -> tuple[Any, Any]:
    return message.content, [(call.name, call.arguments) for call in message.tool_calls]


def overfit(
    config: SftConfig,
    data: TrainingData,
    loader: Loader,
    model: Any,
    rows: int = 32,
    epochs: int = 20,
    learning_rate: float = 1e-3,
) -> dict[str, Any]:
    """Learn a few rows by heart, then ask for them. A falling loss alone proves nothing."""
    parser = data.family.spec.parser
    assert parser is not None

    def first_reply(index: int) -> Message | None:
        start, end = data.examples[index].spans[0]
        ids = data.examples[index].input_ids[start:end]
        try:
            text = data.family.tokenizer.decode(ids, skip_special_tokens=False)
            return parse_reply(parser, text)
        except MalformedReplyError:
            return None

    short = sorted(range(len(data.ids)), key=lambda i: len(data.examples[i].input_ids))
    calling = [i for i in short if (reply := first_reply(i)) and reply.tool_calls][: rows // 2]
    others = [i for i in short if i not in set(calling)][: rows - len(calling)]
    chosen = calling + others
    optimizer = config.optimizer.model_dump() | {"learning_rate": learning_rate}
    trace = _trial(config, _part(data, chosen), loader, epochs=epochs, optimizer=optimizer)

    model.eval()
    right, failures = 0, []
    for index in chosen:
        example = data.examples[index]
        start, end = example.spans[0]
        reply = _generate(model, data.family, example.input_ids[:start], end - start + 32, True)
        wanted = first_reply(index)
        try:
            same = wanted is not None and _essence(parse_reply(parser, reply)) == _essence(wanted)
        except MalformedReplyError:
            same = False
        right += same
        if not same:
            failures.append({"row_id": data.ids[index], "reply": reply[:300]})
    return {
        "passed": trace[-1]["loss"] < 0.1 and right >= 0.9 * len(chosen),
        "rows": len(chosen),
        "rows_with_calls": len(calling),
        "first_loss": trace[0]["loss"],
        "last_loss": trace[-1]["loss"],
        "reproduced": right,
        "failures": failures[:5],
    }


def pilot(
    config: SftConfig, data: TrainingData, loader: Loader, updates: int = 8
) -> dict[str, Any]:
    """Time real updates in the real order, and project the whole run from their median."""
    count = min(len(data.ids), updates * config.effective_batch)
    rows = _trial(config, _part(data, range(count)), loader, epochs=1)
    typical = median(row["seconds"] for row in rows[2:] or rows)
    return {
        "passed": True,
        "seconds_per_update": typical,
        "projected_hours": round(typical * config.updates / 3600, 2),
    }


def qualify(
    config: SftConfig, data: TrainingData, output: Path, loader: Loader = load_model, **options: Any
) -> dict[str, Any]:
    model, matches = loader(config)
    report: dict[str, Any] = {"run": config.run, "inventory": inventory(model, matches, config)}
    fresh = {
        name: copy.deepcopy(parameter.detach().cpu())
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    def same(_: SftConfig) -> tuple[Any, Any]:
        """Every trial starts from the untouched adapter without loading the base again."""
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name in fresh:
                    parameter.copy_(fresh[name])
        return model, matches

    model.eval()
    checks = {
        "known_answer": known_answer(model, data.family),
        "cache_independence": cache_independence(model, data),
        "longest_rows": longest_rows(config, data, same),
        "pilot": pilot(config, data, same),
        "overfit": overfit(config, data, same, model, **options),
    }
    report |= {"checks": checks, "passed": all(check["passed"] for check in checks.values())}
    output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (output / "qualify.json").write_text(text + "\n", "utf-8")
    return report
