# Handoff 02 · Sandbox and evaluation

[Execution plan](../02-sandbox-and-evaluation.md) · [Previous handoff](01-foundation-and-cloud.md) · [Next plan](../03-data-engine-and-dataset.md)

**Status — 02A–02D COMPLETE. 02E complete except for freezing. 02F BLOCKED on the owner setup in [Handoff 01](01-foundation-and-cloud.md#owner-setup).**

**Last updated 2026-12-31 (Asia/Kolkata), Claude Code**

**Next action — once endpoints are available, serve each base with `temper-cloud serve <serve_job>` and probe difficulty on pilot seeds. Then freeze the suite and score the three bases. Plan 03 work with fake generation can start now.**

This is the working record for this plan. Replace pending fields with observations as work proceeds. Use `IN PROGRESS`, `BLOCKED` or `COMPLETE` for execution status. Record scientific targets separately as met, missed or unmeasured. An unsuccessful experiment can still have a complete reproducible record. A dash means no evidence recorded.

## Checkout and input identity

- Branch `main`, pushed to the public GitHub repository since 2026-12-27. The task lists in `configs/eval/tasks/` are therefore public. See `git log`. The session ended with a clean tree.
- Plan 01 handoff read. Its CPU environment, fake policy interface and local provider were used. Real endpoints do not exist yet.
- `uv sync --locked`, Python 3.12.16, `uv.lock` SHA-256 `c4132775939d2ef29b3390d8e5add503b6bb42fe7c087734ae852b8b827b1227`. External scorers need their own environments: `uv sync --no-default-groups --group eval` and `--group bfcl`. Images were rebuilt from `8a17a50` and pass their local GPU checks.
- `temper_sandbox` (core, six domains, `golden`, `coverage`), `temper_engine` (`wire`, `parsers`, `llm`), `temper_eval`, `temper_train/data/splits.py`, `configs/eval/`, three serving jobs. Decisions: [0004](../../docs/adr/0004-sandbox-and-evaluation.md).

## Verify inherited inputs

Check each dependency before using it. Record the revision you actually loaded, how you checked it and which steps a mismatch affects. Continue work that has no dependency on a missing input.

| Source | Input to verify | Actual identity and check |
| --- | --- | --- |
| [Handoff 01](01-foundation-and-cloud.md) | CPU sync and test commands, local provider and verified serving image | CPU commands pass. The serving image runs on a local GPU only and is not in a registry |

## Progress and evidence

For every row give the latest result, exact command or test selector, exit status and a durable log or artifact reference. Distinguish fake, local and live checks. For a skipped check record the reason.

| Work item | Result | Command and exit status | Proof or failure detail |
| --- | --- | --- | --- |
| [02A](../02-sandbox-and-evaluation.md#02a-establish-a-reusable-test-harness) · Fixture and canonical record round trips | Complete | `uv run pytest tests/sandbox/test_records.py tests/sandbox/test_storage.py`, exit 0 | JSON Lines and Parquet, including nulls, nesting and thinking |
| [02B](../02-sandbox-and-evaluation.md#02b-implement-the-first-end-to-end-domain) · Seeded ops episode and mutation traces | Complete | `uv run pytest tests/sandbox/test_first_fixture.py`, exit 0 | `ops/rollback_one/101`, all seven mistakes, stale reference, replay |
| [02C](../02-sandbox-and-evaluation.md#02c-populate-a-concrete-120-template-backlog) · Six domain catalogs and golden policies | Complete | `uv run python -m temper_sandbox.golden check`, exit 0 | 120 recorded episodes in `domains/*/golden.jsonl` |
| [02D](../02-sandbox-and-evaluation.md#02d-make-coverage-and-isolation-measurable) · Coverage, isolation and CPU timing | Complete | `uv run pytest tests/sandbox`, 261 passed in 18.7 s | [coverage.json](../../docs/results/m1/coverage.json), [summary](../../docs/results/m1/README.md) |
| [02E](../02-sandbox-and-evaluation.md#02e-freeze-task-identities-and-reproduce-the-statistics) · Frozen task lists and paired metric tests | Task lists built and validated, still provisional. Statistics complete | `uv run temper-eval validate-suites`, `uv run pytest tests/evalkit tests/engine`, exit 0 | Freezing needs the difficulty probe with real bases |
| [02F](../02-sandbox-and-evaluation.md#02f-prove-baseline-completeness) · Three complete base scorecards | Not run. 0 of 4,800 attempts | `uv run temper-eval report --stage base` exits 1, as it should | Runner proven with scripted models (1,600 attempts) and on a local vLLM server with tiny random models. Forced tool-call tokens of both real tokenizers came back intact |

## Artifacts for the next session

The third column contains proposed locations. Fill the last column with the actual paths or immutable remote revisions, checksums and measured values. Keep raw private data, secret values and signed URLs out of this document.

| Item | Record these details | Planned location | Actual evidence |
| --- | --- | --- | --- |
| Sandbox identity | Code and fixture digests, clock origin, schema version, verified replay command | `packages/sandbox/src/temper_sandbox/` | Sandbox hash `5f3d8ba973f4489754527989ee74063580f19e8b557ab68fec370972027194d9`, clock origin 2026-01-01T00:00:00Z, schema version 1. `python -m temper_sandbox.golden check` |
| Coverage | Tools and templates per domain, goldens passed, wrong cases detected, longest tests and total seconds | `docs/results/m1/coverage.json` | 10 tools and 20 templates per domain, 360 of 360 goldens, 1,641 of 1,641 wrong policies |
| First fixture | Exact ops seed, expected final hash, counterexample and replay test selector | `tests/sandbox/` | Seed 101, final hash `c197140d716eb4c6dae401aad157f8f899b7702b30b0c314662276d2de666ae2`, `tests/sandbox/test_first_fixture.py` |
| Evaluation freeze | Dev/test/heldout IDs, 100/300/100 counts, seed ranges and each digest | `configs/eval/suites.yaml` | `m1-1d046190b4d4`, provisional. File digests inside. Pilot seeds 1,300,000–1,399,999 |
| Overlap input | External IDs, instruction index revision, normalizer, benchmark scorer pins | `configs/eval/` | `external.json` pins 7 sources. `instruction_index.jsonl` holds 5,433 instructions. Normalizer: case-folded words, windows of 13 |
| Base models | Three run IDs, model/tokenizer/parser revisions, precisions, 4,800 internal attempt keys, external counts | `docs/results/m1/baselines.json` | Absent. Revisions, precisions and jobs are pinned in `configs/eval/bases.yaml` |

## Restore and verify

Run `uv run pytest tests/sandbox tests/evalkit --durations=10`. Replay the recorded ops case and run `uv run temper-eval validate-suites --config configs/eval/suites.yaml`. Compare digests to the handoff. Do not regenerate frozen tasks to make a mismatch disappear.

- `uv run temper-eval validate-suites` from the repository root prints `m1-1d046190b4d4 is valid (provisional): dev 100, test 300, heldout 100`.
- Results go to `outputs/eval/<suite>/<run>.sqlite`; keep `TEMPER_EVAL_STORE` on a local Linux disk. Restart with `uv run temper-eval run --run-id base-gemma4-e4b-bf16 --resume`. The first new result is attempt 1 of 1,600.
- No provider job was created. The local check containers have been removed.
- 0 rented GPU hours, $0. Baselines draw on the shared 5–6 hour evaluation allowance. Measure episodes per second on the first base before starting the others.

## Decision for the next session

Fake generation needs the replay contract. Real generation needs frozen splits and the instruction index. Model comparisons need completed, version-matched base scorecards. Report missing suites or changed verifier behavior explicitly.

- Met: 6 domains, 60 tools, 120 templates, all goldens pass, suite under 60 s. Unmeasured: every model score, and whether the tasks are hard enough.
- Plan 03 with fake generation: the replay contract, scripted policies, parsers and split guards are tested. Plan 04 CPU arithmetic is independent of this plan.
- Freezing the suite and all of 02F. They need `TEMPER_LLM_BASE_URL`, so they wait for the owner setup.
- Check first with real models: how often a base answers correctly but in a form that the checks reject, and whether it ends its calls the way the parsers expect. Read 20 failures per base before trusting a score.
- **Plan 04 must render training data with `temper_engine.wire`.** Dots in tool names and our call IDs are not accepted by Mistral.
- Dev and test wording differs from training wording. `pilot` is a fifth split. When2Call is pinned but has no scorer yet. BFCL uses our parsers instead of the server's. Details in ADR 0004.
- `uv.lock` changed, so the images of Plan 01 were replaced. Push the `8a17a50` builds, not the older ones.
- 02E freeze. Run `uv run temper-eval probe --run-id <base>` for each base, add harder templates if a base is near the ceiling, rebuild, then set `status: frozen` in `configs/eval/suites.yaml`. Done when `validate-suites` prints `(frozen)`.

## Session history

Append one entry per session. Keep the summary above current and preserve earlier failures and decisions below. Use `N/A` with a reason for genuinely inapplicable fields.

| Date and owner | Revision | Steps attempted | Outcomes and evidence | Next action |
| --- | --- | --- | --- | --- |
| 2026-12-31, Claude Code | On top of `d8accdd`, see `git log` | 02D, 02E review fixes | **The suite is now `m1-1d046190b4d4`.** `pr_review/inspect_two_checks` had two right answers in 237 of 2,000 seeds, among them the listed task 1200148. Now 0 of 2,000. Three heldout tasks and one golden episode changed, dev and test did not. No model had been scored, so nothing has to be repeated. A seed whose drawn values make no fair task raises `UnusableSeedError`, and whoever chooses seeds takes another. A conversation that outgrows the context now counts as a failed attempt instead of ending the run. Numbers and text that JSON cannot hold are malformed replies. `temper-eval validate-suites`, `python -m temper_sandbox.golden check` and `python -m temper_sandbox.coverage` exited 0 (360 of 360, 1,641 of 1,641). CPU suite: 1,657 passed, 17 skipped. Parity environment, `tests/train tests/export`: 645 passed. `ruff check .`, `ruff format --check .`, `uv lock --check`, `temper-cloud reconcile` and `tests/gpu_preferences.py` (`dpo` and `grpo`, in the training image, same losses as recorded) exited 0. No live jobs or spend. | Unchanged |
| 2026-12-27, Codex | Uncommitted on `ff28891` | 02F review fixes | The scorer checks the loaded revision directory before starting or resuming. `tests/evalkit/test_runner.py` covers vLLM, llama-server and SFT. `tests/evalkit/test_stages.py` exercises both stage decisions with separate matrices. Real scoring skipped because no model is served. CPU `uv run --no-sync pytest -n auto` exited 0 (1,580 passed, 14 skipped). `uv run --no-sync temper-cloud reconcile` exited 0. No live jobs or spend. | When endpoints are available, run `temper-eval check-server` and `temper-eval probe` for each base. |
| 2026-12-27, Cursor | Uncommitted review fixes | None. Review repairs | Scoring commands call `validate()` and `endpoint.verify()`. Dev selection checks the frozen task IDs. `decide` binds the candidate run and revision. Local 32-character revisions can enter the matrix. `uv run pytest tests/evalkit`: passed as part of 1556 CPU tests | Unchanged |
| 2026-12-27, Claude Code | During Plan 06 | None. Note only | vLLM turns text messages into lists for Gemma, and its template then adds a space after the system prompt that training never had. The Gemma serving jobs now pass `--chat-template-content-format string`. No base has been scored, so nothing has to be repeated | Before scoring any base, run `temper-eval check-server --prompts configs/export/prompts/<model>.json` against it |
| 2026-12-26, Claude Code | See `git log` | 02A–02E, 02F tooling | 691 CPU tests and 55 parity tests pass. Suite provisional. No model scored, no spend | Owner setup, then probe, freeze and score |

## Prompt for a fresh session

**If unfinished**

> Read `plan/02-sandbox-and-evaluation.md` and `plan/handoffs/02-sandbox-and-evaluation.md`. Verify the last checkpoint and continue the first unfinished step of Plan 02. Update the handoff with measured results, open issues and the next exact action before stopping.

**For Plan 03 after the required checks pass**

> Read `plan/handoffs/02-sandbox-and-evaluation.md` first, then `plan/03-data-engine-and-dataset.md` and its handoff. Verify the prerequisite evidence and implement Plan 03 only. Continue independent work if a prerequisite is blocked. Update the Plan 03 handoff before ending the session.
