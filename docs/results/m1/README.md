# M1 · Sandbox and evaluation evidence

| Check | Result | Reproduce |
| --- | --- | --- |
| Domains, tools, templates | 6, 60, 120 | `uv run python -m temper_sandbox.coverage` |
| Golden runs passed | 360 of 360 (3 seeds each) | same, stored in `coverage.json` |
| Deliberately wrong policies rejected for the intended reason | 1,641 of 1,641 | same |
| Recorded golden episodes replayed | 120 of 120 | `uv run python -m temper_sandbox.golden check` |
| Sandbox test time, one process | 18.7 s (limit 60 s) | `uv run pytest tests/sandbox --durations=10` |
| Training rows lost to the 13-word overlap rule | 0 in every template | `tests/sandbox/test_templates.py` |
| Suite | `m1-6da401818bd9`, provisional, 100 / 300 / 100 | `uv run temper-eval validate-suites` |

Slowest test: 1.3 s, two processes with different `PYTHONHASHSEED` values computing the same hashes.

## External scorers

Both pinned scorers ran end to end through the adapters against a local stub. These numbers say nothing
about a model.

| Scorer | Prompts | Finding |
| --- | --- | --- |
| lm-eval 0.4.13, IFEval | 541 | The adapter's score equals lm-eval's own |
| bfcl-eval 2026.3.23, five categories | 1,240 | With BFCL's reference calls: simple 99.75%, multiple, parallel and irrelevance 100%. Multi-turn ran, but has no positive control |

## Live server check

vLLM 0.36.0 in the serving image, on a local GTX 1650, with tiny random models.

| Family | Template and tokenizer | Result |
| --- | --- | --- |
| Gemma 4 | real E4B template; real tokenizer for the token check | 40 of 40 episodes ran without a refused request |
| Ministral 3 | real tokenizer in `mistral` mode | 40 of 40 episodes ran without a refused request |

Tool-call tokens were forced with `logit_bias`. With `skip_special_tokens: false` both families return
them in the text. Without it Gemma returns an empty string, so that option must never be dropped.

## Not measured

No base model has been scored. `baselines.json` does not exist.
