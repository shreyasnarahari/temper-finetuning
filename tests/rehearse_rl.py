"""Full-size rehearsals of the M5 and M6 data builders with scripted attempts. No model takes part.

PYTHONPATH=tests python tests/rehearse_rl.py pairs docs/results/m5/pairs-rehearsal.json
PYTHONPATH=tests python tests/rehearse_rl.py prompts docs/results/m6/prompts-rehearsal.json

They need the real tokenizers in ~/.cache/temper/tokenizers and data/imports-v2.
"""

import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from policykit import fill
from temper_engine.overlap import load_evaluation
from temper_sandbox.core.identity import sandbox_hash
from temper_sandbox.core.rng import make_rng
from temper_sandbox.domains import TRAINING_DOMAINS, load_domain
from temper_train.config import RewardSpec, load_dpo, load_grpo
from temper_train.data import pairs, prompts
from temper_train.data.policy_samples import report
from temper_train.rewards import score_turn
from trainkit import ROOT, episodes, real_family

WHAT = "Scripted attempts, so this shows limits and filters. It says nothing about a real model."


def evaluation():
    return load_evaluation(ROOT, Path("configs/eval/suites.yaml"), sandbox_hash())


def scripted(seeds):
    """A golden attempt, two derived wrong ones, and a golden one that repeats its first turn."""
    found = {}
    for domain_name in TRAINING_DOMAINS:
        domain = load_domain(domain_name)
        for template in sorted(domain.templates):
            for seed in seeds:
                task, compiled = (
                    domain.task(template, seed, "train"),
                    domain.compiled(template, seed),
                )
                wrong = make_rng(seed, "rehearsal", task.task_id).sample(list(compiled.wrong), 2)
                again = compiled.golden[:1] if len(compiled.golden) > 1 else ()
                turns = [compiled.golden, *(w.turns for w in wrong), (*again, *compiled.golden)]
                found[task.task_id] = (task, [list(t) for t in turns])
    return found


def rehearse_pairs():
    config, family = load_dpo(ROOT / "configs/train/dpo_ministral3_14b.yaml"), None
    family, known = real_family(config.family), evaluation()
    with tempfile.TemporaryDirectory() as scratch:
        store = fill(Path(scratch) / "s.sqlite", scripted(range(3)))
        policy = pairs.from_samples(store, known, family, context=config.context)
        sampled = report(store)
    imported = pairs.from_imports(
        pairs.read_import_pairs(ROOT / config.pairs.imports),
        known,
        family,
        context=config.context,
        count=config.pairs.imported,
        seed=config.seed,
    )
    order = pairs.order_of([*policy.rows, *imported.rows], config.seed)
    found = pairs.summarize(policy, imported, order, sampled, config.pairs.target)
    return {"what": WHAT, **found}


def rehearse_prompts():
    config = load_grpo(ROOT / "configs/train/grpo_gemma4_e4b.yaml")
    family, known = real_family(config.family), evaluation()
    kinds = {"direct": 230, "clarify": 100, "recover": 160, "parallel": 140, "multi": 280}
    records = episodes(kinds | {"single": 60, "distract": 30})
    found = prompts.cut_all(records, known, family, config.prompt_tokens)
    rows = prompts.choose(found.rows, 1000, config.prompts.per_template, config.seed)
    started = time.perf_counter()
    text = "I will look into it.<turn|>"
    for row in rows:
        score_turn(row, text, family="gemma4", spec=RewardSpec())
    seconds = time.perf_counter() - started
    summary = prompts.summarize(found, rows)
    support = summary.pop("support_by_template")
    skipped = {name: tally for name, tally in support.items() if tally.get("skipped")}
    return {
        "what": WHAT,
        "trajectories": dict(kinds),
        **summary,
        "templates_seen": len(support),
        "templates_with_skipped_prefixes": skipped,
        "milliseconds_per_score": round(1000 * seconds / len(rows), 2),
        "calls_per_kind": dict(Counter(r.kind for r in found.rows)),
    }


if __name__ == "__main__":
    started = time.perf_counter()
    document = {"pairs": rehearse_pairs, "prompts": rehearse_prompts}[sys.argv[1]]()
    target = Path(sys.argv[2])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(document, indent=1) + "\n", "utf-8")
    print(f"{time.perf_counter() - started:.0f} s")
