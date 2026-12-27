"""DPO and GRPO with the production loader, on toy versions of the real architectures.

Unsloth replaces TRL's trainers when it is imported, so parity with plain TRL says nothing about the
training image. Run it there, on any NVIDIA card:

    docker run --rm --network none <GPU options> -v "$PWD":/src:ro -w /src \\
      -e PYTHONPATH=tests:packages/sandbox/src:packages/engine/src:packages/train/src \\
      <training image> python tests/gpu_preferences.py dpo    # or grpo

Loss and gradients are recomputed from plain logits with the M3 functions. It says nothing about
real weights, memory or speed.
"""

import json
import sys
import tempfile
from pathlib import Path

import gpu_training  # noqa: F401  # imports unsloth first and allows emulated bf16

import dpotoy  # isort: skip
import grpotoy  # isort: skip
import torch  # isort: skip
import transformers  # isort: skip
from temper_train import dpo, grpo
from temper_train.models import load_model
from temper_train.parents import continued
from temper_train.scratch.dpo_loss import dpo_loss, sequence_log_probs, token_log_probs
from temper_train.scratch.grpo_math import clipped_surrogate, dapo_loss, group_advantages
from temper_train.sft import wrap_tokenizer
from temper_train.store import LocalStore
from temper_train.trace import compare, read_trace
from trainkit import toy_families


def saved_base(root: Path, family: object, name: str) -> Path:
    """The toy with merged weights on disk, where Unsloth can load it."""
    ends = {"ends": True} if name == grpotoy.NAME else {}
    if ends:
        wrapped, _ = grpotoy.fresh(family)(grpotoy.config())
        model = wrapped.unload()
    else:
        from tinymodels import tiny

        model = tiny(name, family.tokenizer.get_vocab_size())
    model.to(torch.bfloat16).save_pretrained(root / "model")
    wrap_tokenizer(family).save_pretrained(root / "model")
    return root / "model"


def saved_parent(root: Path, settings: object) -> Path:
    model, _ = load_model(settings)
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".lora_B." in name:
                noise = torch.randn(parameter.shape, generator=generator)
                parameter.copy_(0.05 * noise.to(parameter))
    model.save_pretrained(root / "parent")
    return root / "parent"


class Spy(transformers.TrainerCallback):
    """Compares the accumulated gradients with those of the undivided batch."""

    def __init__(self, scratch: object) -> None:
        self.scratch, self.rows = scratch, []

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs) -> None:
        if len(self.rows) == 2:
            return
        named = [p for p in model.parameters() if p.requires_grad]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = self.scratch(model, state.global_step)
        if loss is None:
            return
        grads = torch.autograd.grad(loss, named)
        ours = torch.cat([g.flatten().double() for g in grads])
        theirs = torch.cat([p.grad.flatten().double() for p in named])
        cosine = torch.nn.functional.cosine_similarity(ours, theirs, dim=0)
        self.rows.append(
            {
                "loss": float(loss.detach()),
                "cosine": float(cosine),
                "norm_ratio": float(theirs.norm() / ours.norm()),
            }
        )


def run(kind: str) -> dict[str, object]:
    root = Path(tempfile.mkdtemp())
    toy = dpotoy if kind == "dpo" else grpotoy
    family = toy_families(root / "families")[toy.NAME]
    base = saved_base(root, family, toy.NAME)
    changes = {
        "loader": "unsloth",
        "base": {"repository": str(base), "revision": "a" * 40, "storage": "bf16"},
        "optimizer": {"name": "adamw_8bit", "learning_rate": 0.01, "max_grad_norm": 1e9},
    }
    if kind == "grpo":
        changes |= {"total_updates": 4, "milestone_updates": [2]}
    settings = toy.config(**changes)
    data = toy.pair_set(family) if kind == "dpo" else toy.prompt_set(family)
    parent = saved_parent(root, settings)
    held = {}

    def remember(make):
        def wrapped(*args, **kwargs):
            held["trainer"] = make(*args, **kwargs)
            return held["trainer"]

        return wrapped

    dpo.make_trainer, grpo.make_trainer = remember(dpo.make_trainer), remember(grpo.make_trainer)

    def dpo_scratch(model, step):
        rows = range(step * settings.effective_batch, (step + 1) * settings.effective_batch)
        pad = family.token_id(family.spec.pad)
        batch = dpo.collate_pairs([dpo._row(data.examples[i], i) for i in rows], pad)
        batch = {k: v.cuda() for k, v in batch.items()}
        labels = batch["input_ids"].masked_fill(batch["completion_mask"] == 0, -100)
        inputs = {k: batch[k] for k in ("input_ids", "attention_mask")}
        policy = sequence_log_probs(model(**inputs).logits, labels)
        with torch.no_grad(), model.disable_adapter():
            reference = sequence_log_probs(model(**inputs).logits, labels)
        return dpo_loss(*policy.chunk(2), *reference.chunk(2), beta=settings.beta).loss

    def grpo_scratch(model, step):
        rollouts = held["trainer"].rollouts
        rows = [(data.tokens[r.prompt_id], r.tokens, r.truncated) for r in rollouts]
        width = max(len(p) + len(c) for p, c, _ in rows)
        ids = torch.full((len(rows), width), family.token_id(family.spec.pad))
        labels = torch.full((len(rows), width), -100)
        for i, (prompt, completion, cut) in enumerate(rows):
            whole = len(prompt) + len(completion)
            ids[i, :whole] = torch.tensor(prompt + completion)
            if not cut:
                labels[i, len(prompt) : whole] = torch.tensor(completion)
        ends = torch.tensor([[len(p) + len(c)] for p, c, _ in rows])
        attention = (torch.arange(width) < ends).long()
        logits = model(input_ids=ids.cuda(), attention_mask=attention.cuda()).logits
        values, scored = token_log_probs(logits, labels.cuda())
        totals = torch.tensor([r.score.total for r in rollouts]).double()
        advantages = group_advantages(totals, settings.completions).float().cuda()
        ratios = torch.exp(values - values.detach())
        found = dapo_loss(clipped_surrogate(ratios, advantages), scored)
        return found.loss if advantages.any() else None

    def leg(store: str, attempt: str, **options) -> tuple[int, list[dict]]:
        start = dpo.run_dpo if kind == "dpo" else grpo.run_grpo
        extra = {} if kind == "dpo" else {"scorer": grpotoy.first_letter}
        code = start(
            settings,
            data,
            LocalStore(root / store, "r"),
            loader=continued(parent),
            attempt_id=attempt,
            output_dir=root / store / attempt,
            resume=True,
            **extra,
            **options,
        )
        return code, read_trace(root / store / attempt / "trace.jsonl")

    spy = Spy(dpo_scratch if kind == "dpo" else grpo_scratch)
    code, control = leg("control", "c1", callbacks=[spy])
    trainer = held["trainer"]
    middle = 2
    first_code, first = leg("split", "a1", stop_after=middle)
    rest_code, rest = leg("split", "a2")
    resumed = compare(control, [*first, *rest], first=1, last=len(control), tolerance=1e-3)
    report = {
        "kind": kind,
        "gpu": torch.cuda.get_device_name(),
        "trainer": [c.__name__ for c in type(trainer).__mro__[1:4]],
        "adapters": list(trainer.model.peft_config),
        "exit_codes": [code, first_code, rest_code],
        "losses": [row["loss"] for row in control],
        "gradients_against_scratch": spy.rows,
        "resume_error": resumed.max_error,
        "resume_passed": resumed.passed,
    }
    good = all(r["cosine"] > 0.99 and abs(r["norm_ratio"] - 1) < 0.05 for r in spy.rows)
    report["passed"] = bool(spy.rows) and good and resumed.passed
    return report


if __name__ == "__main__":
    print("RESULT " + json.dumps(run(sys.argv[1])))
