"""The production loader (Unsloth) and trainer on toy versions of the real architectures.

Runs inside the training image on any NVIDIA card, because Unsloth does not start without one:

    docker run --rm --network none <GPU options> -v "$PWD":/src:ro -w /src \\
      -e PYTHONPATH=tests:packages/sandbox/src:packages/engine/src:packages/train/src \\
      <training image> python tests/gpu_training.py gemma-4-e4b bf16

It proves that adapters land on the right layers, that every supervised token weighs the same, that
a stopped run continues, and that the qualification step works. It says nothing about real weights.
"""

import json
import sys
import tempfile
from pathlib import Path

import unsloth  # must come before transformers

import torch  # isort: skip
import transformers.training_args  # isort: skip
import unsloth.models._utils as unsloth_state  # isort: skip
from temper_sandbox.core.records import Message
from temper_train.config import SftConfig
from temper_train.data.collate import collate
from temper_train.models import load_model
from temper_train.qualify import cache_independence, longest_rows, pilot
from temper_train.scratch.dpo_loss import token_log_probs
from temper_train.sft import prepare, run_sft
from temper_train.store import LocalStore
from temper_train.trace import compare, read_trace
from tinymodels import tiny
from trainkit import toy_families

ROWS = 16
# Small cards emulate bf16. That is slow but exact enough here. Real runs must not do this, so the
# trainer itself keeps the check. PyTorch, transformers and Unsloth each ask on their own.
torch.cuda.is_bf16_supported = lambda *args, **kwargs: True
transformers.training_args.is_torch_bf16_gpu_available = lambda: True
unsloth_state.SUPPORTS_BFLOAT16, unsloth_state._BF16_BY_DEVICE = True, None


def conversation(number: int) -> tuple[list[Message], list[object]]:
    text = "ok " * (1 + number % 5)
    return [Message(role="user", content=f"q{number}"), Message(role="assistant", content=text)], []


def main(name: str, storage: str) -> dict[str, object]:
    root = Path(tempfile.mkdtemp())
    family = toy_families(root / "families")[name]
    model = tiny(name, family.tokenizer.get_vocab_size() + 8)
    # A random model finds every token equally hard, so any way of averaging gives the same loss.
    # Longer output vectors for the letters of the replies make their losses very different.
    with torch.no_grad():
        letters = [family.token_id(letter) for letter in "ok"]
        model.get_output_embeddings().weight[letters] *= 12
    model.to(torch.bfloat16).save_pretrained(root / "model")
    # Unsloth loads a tokenizer beside the model.
    from temper_train.sft import wrap_tokenizer

    wrap_tokenizer(family).save_pretrained(root / "model")
    del model
    config = SftConfig.model_validate(
        {
            "run": "toy",
            "family": name,
            "loader": "unsloth",
            "base": {"repository": str(root / "model"), "revision": "a" * 40, "storage": storage},
            "data": {"mixture": "m", "parent": "p", "subset": "all", "rows": ROWS},
            "adapter": {"rank": 4, "alpha": 8},
            "optimizer": {
                "name": "paged_adamw_8bit" if storage == "nf4" else "adamw_8bit",
                "learning_rate": 0.01,
            },
            "context": 512,
            "micro_batch": 2,
            "accumulation": 2,
            "epochs": 1,
            "milestone_rows": [8],
        }
    )
    ids = [f"row-{number}" for number in range(ROWS)]
    data = prepare(config, ids, [conversation(number) for number in range(ROWS)], family)

    def leg(store: str, attempt: str, **options: object) -> tuple[int, list[dict]]:
        output = root / store / attempt
        code = run_sft(
            config,
            data,
            LocalStore(root / store, "r"),
            attempt_id=attempt,
            output_dir=output,
            resume=True,
            **options,
        )
        return code, read_trace(output / "trace.jsonl")

    codes = []
    code, control = leg("control", "c1")
    codes.append(code)
    code, first = leg("split", "a1", stop_after=2)
    codes.append(code)
    code, rest = leg("split", "a2")
    codes.append(code)
    resumed = compare(control, [*first, *rest], first=1, last=4, tolerance=1e-3)

    model, matches = load_model(config)
    batch = {k: v.cuda() for k, v in collate([vars(e) for e in data.examples[:4]], 0).items()}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    values, scored = token_log_probs(logits.float(), batch["labels"])
    expected = float(-values.sum() / scored.sum())
    halves = [float(-values[i : i + 2].sum() / scored[i : i + 2].sum()) for i in (0, 2)]
    inventory = json.loads((root / "control" / "c1" / "inventory.json").read_text("utf-8"))
    inventory.pop("names")

    def fresh(_: SftConfig) -> tuple[object, object]:
        return model, matches

    return {
        "model": name,
        "storage": storage,
        "gpu": torch.cuda.get_device_name(),
        "unsloth": unsloth.__version__,
        "exit_codes": codes,
        "inventory": inventory,
        "first_loss": control[0]["loss"],
        "token_weighted_loss": expected,
        "microbatch_average_would_be": sum(halves) / 2,
        "losses": [row["loss"] for row in control],
        "resume_error": resumed.max_error,
        "resume_passed": resumed.passed,
        "cache_independence": cache_independence(model.eval(), data),
        "pilot": pilot(config, data, fresh, updates=3),
        "longest_rows": longest_rows(config, data, fresh),
    }


if __name__ == "__main__":
    print("RESULT " + json.dumps(main(*sys.argv[1:3])))
