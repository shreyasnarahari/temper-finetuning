# 0001 · One lock, mutually exclusive dependency groups

2026-12-26 · Accepted · Affects both images, CI and every package that uses the Hub

## Finding

The source plan pins cannot be installed together. Resolving them for Python 3.12 on Linux gave:

- `unsloth 2026.12.8` requires `typer <0.29`. The plan pins 0.29.3.
- `datasets 4.8.5` requires `huggingface-hub <2.0`. The plan pins 2.7.0.
- `vllm 0.36.0` requires `huggingface-hub >=2.6.0`, so the training and serving environments can never
  share a Hub version.
- `bfcl-eval 2026.3.23` resolves to torch 2.16.0 and NumPy 1.26, so it stays apart from everything.

## Decision

Keep one `uv.lock` with groups that uv treats as conflicting: `cpu`, `parity`, `train`, `serve`, `eval`
and `bfcl`. `export` extends `train`. Change only the two pins that have to move:

| Package | Plan | Training | Serving and CPU |
| --- | --- | --- | --- |
| huggingface-hub | 2.7.0 | 1.33.0 | 2.7.0 |
| typer | 0.29.3 | 0.28.0 | 0.28.0 |

Every other pin in the plan resolves as written. `llmcompressor` had no pin in the plan and is 0.15.0.
W&B is the logging backend. The optional `runpod` SDK is not installed.

## Consequences

Checkpoint and record code must work on both Hub majors. The fake Hub in `tests/fake_hub.py` binds every
call to the installed `HfApi` signature, and CI runs those tests in `cpu` (2.7.0) and `parity` (1.33.0).
