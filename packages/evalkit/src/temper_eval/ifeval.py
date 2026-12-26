"""IFEval through the pinned lm-eval scorer. Runs in the `eval` environment."""

import json
import os
from pathlib import Path
from typing import Any

from .external import ids
from .metrics import IncompleteResultsError

METRIC = "prompt_level_strict_acc"


def command(model: str, base_url: str, output: Path, concurrency: int = 32) -> list[str]:
    arguments = {
        "model": model,
        "base_url": f"{base_url.rstrip('/')}/chat/completions",
        "num_concurrent": concurrency,
        "max_retries": 4,
        "tokenized_requests": False,
    }
    return [
        "lm_eval",
        "run",
        "--model",
        "local-chat-completions",
        "--model_args",
        ",".join(f"{key}={value}" for key, value in arguments.items()),
        "--tasks",
        "ifeval",
        "--apply_chat_template",
        "--log_samples",
        "--output_path",
        str(output),
    ]


def environment(api_key: str | None) -> dict[str, str]:
    """lm-eval reads the endpoint key from OPENAI_API_KEY."""
    return {**os.environ, "OPENAI_API_KEY": api_key or "unused"}


def _only(directory: Path, pattern: str) -> Path:
    found = sorted(directory.rglob(pattern))
    if len(found) != 1:
        raise IncompleteResultsError(f"{directory} has {len(found)} files like {pattern}, need one")
    return found[0]


def read(output: Path, index: Path) -> dict[str, Any]:
    """Accept a score only when every pinned prompt was answered once."""
    results = json.loads(_only(output, "results_*.json").read_text("utf-8"))
    lines = _only(output, "samples_ifeval_*.jsonl").read_text("utf-8").split("\n")
    samples = [json.loads(line) for line in lines if line]
    answered = [str(sample["doc"]["key"]) for sample in samples]
    pinned = ids(index, "ifeval")
    if len(answered) != len(set(answered)) or set(answered) != pinned:
        raise IncompleteResultsError(
            f"IFEval covers {len(set(answered) & pinned)} of {len(pinned)} pinned prompts"
        )
    value = sum(bool(sample[METRIC]) for sample in samples) / len(samples)
    reported = results["results"]["ifeval"][f"{METRIC},none"]
    if abs(value - reported) > 1e-9:
        raise IncompleteResultsError(f"IFEval reports {reported}, its samples give {value}")
    return {
        "metric": METRIC,
        "value": value,
        "n": len(samples),
        "lm_eval": results["lm_eval_version"],
    }
