# Working in this repository

Temper trains a small tool-using agent and grades every trajectory and reward with code. The design is
in `project-plan/`. The work is split into six plans under `plan/`.

## Sessions

1. Read the matching file in `plan/` and its record in `plan/handoffs/` before editing.
2. Continue from the first unfinished step. Check the last recorded result before trusting it.
3. Before stopping, update the handoff with evidence: commands, exit codes, file paths, live
   resources and the exact next action. Mark a skipped check as skipped and say why.

## Commands

```bash
uv sync                      # CPU environment
uv run pytest -n auto        # offline suite
uv run ruff check . && uv run ruff format --check .
uv run temper-cloud run configs/jobs/smoke.yaml --provider local
uv run temper-engine run --config configs/engine/fake.yaml --resume  # the data engine, no model
```

On a Windows drive under WSL, keep the environment on the Linux disk:
`export UV_PROJECT_ENVIRONMENT=$HOME/.cache/temper/venv-cpu`.

Training libraries live in a separate environment (`docs/adr/0001-dependency-groups.md`):
`uv sync --no-default-groups --group dev --group parity`.

## Rules

**Determinism.** Sandbox and engine code never reads wall time or global randomness. Use
`temper_sandbox.core.rng` and `FakeClock`. IDs derive from content, never from time.

**Provenance.** Every data row carries `source` and `license`. Every run records its commit, image
digest, lock hash, data hash and seed. Attempt records are never edited.

**Models.** No Qwen models and no Qwen-generated data. No paid API teacher. No model grades an episode
or a reward. LoRA or QLoRA on one GPU only.

**Evaluation splits.** `dev` selects checkpoints. `test` and `heldout` only report results. `pr_review`
is the held-out domain and never enters training data. Task lists are frozen by hash after M1. A
verifier fix bumps the sandbox version and re-scores every model.

**Providers.** Only `packages/cloud` may import `modal` or `runpod`, or name their API hosts. Job files
stay provider-neutral. Workloads run as subprocesses of the entrypoint.

**Imports between packages.**

| Package | May import |
| --- | --- |
| `temper_sandbox` | nothing from the workspace |
| `temper_engine` | sandbox |
| `temper_train`, `temper_eval` | sandbox, engine |
| `temper_cloud` | nothing from the workspace |

**Secrets.** Config files and job files hold names only. Anything printed or stored passes through
`temper_cloud.redact`.

**Money.** A launch that has no current price, no image digest or no remaining balance must fail. Never
start a second live attempt of a run. After a session, `temper-cloud reconcile` must report no live job.

`tests/test_repo_rules.py` enforces the import, provider and model rules.
