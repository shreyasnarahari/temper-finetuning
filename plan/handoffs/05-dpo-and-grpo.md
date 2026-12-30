# Handoff 05 · DPO and GRPO

[Execution plan](../05-dpo-and-grpo.md) · [Previous handoff](04-training-math-and-sft.md) · [Next plan](../06-export-and-release.md)

**Status — BLOCKED on inputs. The code and offline proofs of 05A–05E are complete. Nothing was sampled or trained, because no SFT parent, v0.1 dataset or frozen suite exists. 05F has its tools and no outcome.**

**Last updated 2026-12-31 (Asia/Kolkata), Claude Code**

**Next action — none in this plan until M4 has selected both parents. Then pin `parent` and `dataset_sha256` in `configs/train/dpo_ministral3_14b.yaml` and `configs/train/grpo_gemma4_e4b.yaml`, and follow "Restore and verify".**

This is the working record for this plan. Replace pending fields with observations as work proceeds. Use `IN PROGRESS`, `BLOCKED` or `COMPLETE` for execution status. Record scientific targets separately as met, missed or unmeasured. An unsuccessful experiment can still have a complete reproducible record. A dash means no evidence recorded.

## Checkout and input identity

- **Uncommitted.** Working tree on top of `ff28891` on `main`. It also holds the earlier uncommitted change of the owner's xLAM and quota decision (`configs/data/`, `configs/engine/`, `sft-v1`, Handoffs 01, 03 and 04). That change was there before this session. Only one line was added to Handoff 04.
- Handoffs 01 to 04 read. The baseline before the work: 1,113 CPU tests and 226 parity tests passed, as recorded.
- `uv.lock` is unchanged. Python 3.12.16. The local images of `8a17a50` were used with the working tree mounted. They must be rebuilt before a job, because they hold old code.
- New in `temper_train`: `data/policy_samples`, `data/pairs`, `data/prompts`, `data/curriculum`, `progress`, `rewards`, `dpo`, `grpo`, `parents`, `runs`, `qualify_rl`, `reviews`. `sft` now uses `runs`. New elsewhere: `temper_engine.derived`, `temper_eval.serving`, `temper_eval.decision`. Decisions: [0007](../../docs/adr/0007-preferences-and-rewards.md).
- Commands: `temper-train record-loading`, `sample`, `pairs`, `prompts`, `dpo`, `grpo`, `review`, `qualify --stage`, and `temper-eval serve-adapter` and `decide`. Five new job files. The sandbox is unchanged, so the suite ID is too.

## Verify inherited inputs

Check each dependency before using it. Record the revision you actually loaded, how you checked it and which steps a mismatch affects. Continue work that has no dependency on a missing input.

| Source | Input to verify | Actual identity and check |
| --- | --- | --- |
| [Handoff 01](01-foundation-and-cloud.md) | Image digests, recovery instructions and remaining spend | No registry digests and no provider credentials. $150 cap untouched. Blocks every job |
| [Handoff 02](02-sandbox-and-evaluation.md) | Frozen scoring protocol, verifier hash and dev selection rules | `m1-1d046190b4d4` validates and is still provisional. The builders refuse a provisional suite |
| [Handoff 03](03-data-engine-and-dataset.md) | Eligible task list, When2Call preference inputs and verified prefixes | 3,000 preferences in `data/imports-v2` read and rendered. No v0.1, so no task list and no prefixes |
| [Handoff 04](04-training-math-and-sft.md) | Two SFT parent revisions, reference arithmetic checks and tokenizer settings | Scratch math and pinned families used unchanged. **No parent exists.** The three library defaults were checked, see ADR 0007 |

## Progress and evidence

For every row give the latest result, exact command or test selector, exit status and a durable log or artifact reference. Distinguish fake, local and live checks. For a skipped check record the reason.

| Work item | Result | Command and exit status | Proof or failure detail |
| --- | --- | --- | --- |
| [05A](../05-dpo-and-grpo.md#05a-prove-sampling-identity-and-coverage) · Four-slot sampling and parent identity | Offline complete. **No sample of a real model** | `uv run pytest tests/train/test_policy_samples.py tests/train/test_rl_cli.py`, exit 0 | The 12-slot case of the plan. Adapter serving checked with real vLLM and a toy: [serving-check.json](../../docs/results/m5/serving-check.json) |
| [05B](../05-dpo-and-grpo.md#05b-test-the-preference-decision-and-mask-with-actual-branches) · Pair decisions, masks and source accounting | Offline complete, all five acceptance rows. **No real pairs** | `uv run pytest tests/train/test_pairs.py`, exit 0 | [Rehearsal](../../docs/results/m5/pairs-rehearsal.json) with scripted attempts and the real import pairs |
| [05C](../05-dpo-and-grpo.md#05c-prove-the-reference-and-detect-displacement-before-promotion) · DPO reference, displacement checks and M5 decision | Trainer, reference and panel proven on toys. **Not trained, no decision** | `python -m pytest tests/train/test_dpo.py` in the parity environment, exit 0. `tests/gpu_preferences.py dpo` in the training image, exit 0 | [toy-training.json](../../docs/results/m5/toy-training.json) |
| [05D](../05-dpo-and-grpo.md#05d-specify-progress-oracles-before-generating-rewards) · GRPO prefix replay and domain predicates | Complete for all 75 calling templates. **No prompts from real trajectories** | `uv run pytest tests/train/test_progress.py tests/train/test_rewards.py tests/train/data/test_prompts.py`, exit 0 | [Rehearsal](../../docs/results/m6/prompts-rehearsal.json), [probes](../../docs/results/m6/README.md#synthetic-probes) |
| [05E](../05-dpo-and-grpo.md#05e-validate-one-complete-grpo-update-and-a-resume) · 64-completion update, curriculum and recovery | Offline complete. **Not trained** | `uv run pytest tests/train/test_group_update.py`, `python -m pytest tests/train/test_grpo.py` in the parity environment and `tests/gpu_preferences.py grpo` in the training image, all exit 0 | [toy-training.json](../../docs/results/m6/toy-training.json) |
| [05F](../05-dpo-and-grpo.md#05f-package-independently-reproducible-outcomes) · GRPO outcome and independent candidate lineage | Not run. The decision format, gates, stop rule and review sheets are tested with made-up results | `uv run pytest tests/evalkit/test_decision.py tests/train/test_reviews.py`, exit 0 | 0 of 3 real reward-hacking cases |

## Artifacts for the next session

The third column contains proposed locations. Fill the last column with the actual paths or immutable remote revisions, checksums and measured values. Keep raw private data, secret values and signed URLs out of this document.

| Item | Record these details | Planned location | Actual evidence |
| --- | --- | --- | --- |
| Policy samples | Schedule digest, number of tasks, slot status, retry keys and completed histogram | `docs/results/m5/` | Absent. `~/.cache/temper/samples/<run>.sqlite` holds them, `temper-train sample` prints the counts |
| Pairs | Number by source, unique tasks, parent revision, selected keys and ordered digest | `docs/results/m5/pairs.json` | Absent. Written by `temper-train pairs`, with the rows in `data/dpo-v1` |
| M5 outcome | SFT parent, reference choice, adapter, beta, loss, dev choice, pass^3 interval and test delta | `docs/results/m5/decision.json` | Absent. Reference decided: the base with the adapter off. Beta 0.1, plain sigmoid |
| M6 training state | E4B parent, prefix set, curriculum digest, last complete group and next update, reward version | `docs/results/m6/` | Absent. Reward version `r1`. The curriculum is `curriculum.json` in each checkpoint |
| M6 outcome | Checkpoint revision, update count, step-600 decision, reward trend, heldout gain and paired interval | `docs/results/m6/decision.json` | Absent |
| Reviews | 20-sample review counts, distinct real findings, regression tests, fixes and invalidated results | `docs/results/m6/reviews/` | Absent, 0 reviews |
| Merge inputs | 31B SFT pointer plus two selected candidate revisions, base revisions and adapter composition order | `docs/results/m4/selection.json` | Absent. Merge one adapter per model: DPO and GRPO continue the SFT adapter and already contain it |

## Restore and verify

Run `uv run pytest tests/train/test_policy_samples.py tests/train/test_pairs.py tests/train/test_dpo.py tests/train/test_rewards.py tests/train/test_group_update.py`. Determine which branch is unfinished before loading a model. Recheck the last complete optimizer boundary and active reward or objective version.

From the repository root, with `UV_PROJECT_ENVIRONMENT` on the Linux disk. The parity environment is `~/.cache/temper/venv-parity` on this machine.

```bash
uv run pytest -n auto                                              # 1290 passed, 13 skipped
~/.cache/temper/venv-parity/bin/python -m pytest -n 4 tests/train  # 419 passed, 1 skipped

# M5, after M4 has selected the Ministral parent, v0.1 is sealed and the suite is frozen.
# Pin parent and sampling.dataset_sha256 first, commit, then rebuild and push both images.
uv run temper-cloud serve configs/jobs/sample_ministral3_14b.yaml
uv run temper-train record-loading --config configs/train/dpo_ministral3_14b.yaml --task <dev task>
uv run temper-train sample --config configs/train/dpo_ministral3_14b.yaml --handle profile-1 --tasks 100
uv run temper-train pairs --config configs/train/dpo_ministral3_14b.yaml --dry-run   # expected yield
uv run temper-train sample --config configs/train/dpo_ministral3_14b.yaml --handle rest-1
uv run temper-train pairs --config configs/train/dpo_ministral3_14b.yaml             # prints two pins
uv run temper-train publish data/dpo-v1
uv run temper-cloud run configs/jobs/qualify_dpo_ministral3_14b.yaml --provider runpod
uv run temper-cloud run configs/jobs/dpo_ministral3_14b.yaml --provider runpod

# M6, after M4 has selected the E4B parent. Independent of M5.
uv run temper-train prompts --config configs/train/grpo_gemma4_e4b.yaml              # prints one pin
uv run temper-train publish data/grpo-v1
uv run temper-cloud run configs/jobs/qualify_grpo_e4b.yaml --provider runpod
uv run temper-cloud run configs/jobs/grpo_e4b.yaml --provider runpod --stop-after-checkpoint 400
```

- The loading trace is best recorded right after M4 scored the checkpoint, not at the start of the sampling session. Recorded and checked in one session, it only shows that the server repeats itself.
- The first new result will be the histogram of 0 to 4 successes for 100 tasks.
- `sft` now runs on the shared harness. The check of Plan 04 in the training image was repeated for E4B and gives the same losses as [its record](../../docs/results/m4/toy-training.json).
- No provider job was created. The local check containers are gone.
- 0 rented GPU hours, $0. The job files allow $8 for sampling, $6 for DPO, $2 for each qualification and $20 for the whole GRPO run, as upper limits. The plan expects 14 to 17 hours.

## Decision for the next session

DPO and GRPO can finish independently. Explicitly label the status of each adapter, including failed improvement targets, missing audits and any superseded verifier version. Plan 06 can stage a complete lineage while another remains blocked.

- Met: the offline checks above. Unmeasured: every scientific target of M5 and M6. Missed: none.
- Can start now: nothing that needs a model. Plan 06 can prepare its export tools, with the composition rule above.
- Blocked: sampling, pairs, both runs and all scores. The chain is owner setup ([Handoff 01](01-foundation-and-cloud.md#owner-setup)), base scores, frozen suite, v0.1, `sft-v1`, SFT, selection.
- **Deviation for the owner to confirm:** a call on a `clarify` task costs 0.5, as on a `no_call` task. The plan charges only `no_call`. With its weights the reward favors calling over a weak question. `reward.clarify: 0` restores the plan.
- Other deviations: displacement is reported and saved, but does not stop the run. The GRPO loss is ours, not Unsloth's. The learning rate of GRPO is constant. Dev decides at step 600, as the plan proposes.
- Two bugs that would have cost a paid run were found on toys: one prompt twice in an update, and TRL's copy of the adapter as the reference.
- Not implemented: `selection.json` (Plan 04), a matrix with the trained runs for `temper-eval run`, a debug configuration for 64 prompts and 50 updates (the qualification runs 6), and a reader for finished review sheets.
- Since Plan 06, `configs/eval/trained.yaml` and `exports.yaml` are matrices for the trained runs.
- Unverified until a real card runs it: a LoRA on Ministral in Mistral's weight format, memory, and the assumption that half of the screened prompts are mixed.
- First unfinished step: 05A on the real parent. Open `configs/train/dpo_ministral3_14b.yaml`. Done when `temper-train sample` shows every slot as `complete` or `lost`.

## Session history

Append one entry per session. Keep the summary above current and preserve earlier failures and decisions below. Use `N/A` with a reason for genuinely inapplicable fields.

| Date and owner | Revision | Steps attempted | Outcomes and evidence | Next action |
| --- | --- | --- | --- | --- |
| 2026-12-31, Claude Code | On top of `d8accdd`, see `git log` | 05A, 05C, 05E review fixes | **GRPO budget:** `max_cost_usd` covers the whole run, not a segment. `grpo_e4b.yaml` now allows $20 for three launches of 6 hours at $1.09. With $8 the second launch got 1.34 hours and the third was refused. A stop during a screening ends after the current generation batch and saves the last finished update, also before the first one. The DPO panel takes different pairs only, so the qualification scores all 32 instead of about 4. A resume no longer repeats a panel score, which hid the third decline in a row. A branch still does, because it starts a new series. `sample` knows the context length. CPU suite: 1,657 passed, 17 skipped. Parity environment, `tests/train tests/export`: 645 passed. `ruff check .`, `ruff format --check .`, `uv lock --check`, `temper-cloud reconcile` and `tests/gpu_preferences.py` (`dpo` and `grpo`, in the training image, same losses as recorded) exited 0. No live jobs or spend. | Unchanged |
| 2026-12-27, Codex | Uncommitted on `ff28891` | 05A, 05B, 05D, 05F review fixes | Sampling hashes the namespace once per client. Rates count only newly completed work. Pair builds and previews verify the current schedule, including adapter and dataset digests. Use a new store for the expanded schedule. Prompt rows keep their source. Decisions check the dev suite, selected checkpoint and scored identity. See `tests/train/test_policy_samples.py`, `tests/train/test_rl_cli.py` and `tests/evalkit/test_decision.py`. Real sampling skipped pending M4. CPU `uv run --no-sync pytest -n auto` exited 0 (1,580 passed, 14 skipped). `~/.cache/temper/venv-parity/bin/python -m pytest -n 4 tests/train tests/export` exited 0 (632 passed, one PyTorch warning). `uv run --no-sync temper-cloud reconcile` exited 0. No live jobs or spend. | Pin M4 parents and v0.1 in both training configs before sampling. For decisions use `--matrix configs/eval/exports.yaml --parent-matrix configs/eval/trained.yaml`. |
| 2026-12-27, Cursor | Uncommitted review fixes | None. Review repairs | Truncated GRPO turns score 0. GRPO refuses adapter dropout. Imported DPO pairs drop a prohibited generator. The DPO panel allows small reference drift. Parity `pytest tests/train tests/export`: 622 passed | Unchanged |
| 2026-12-27, Claude Code | Uncommitted, on `ff28891` | 05A to 05E without a model, tools of 05F | 1,290 CPU and 419 parity tests pass, two checks in the training image and one in the serving image. Nothing sampled or trained, no spend | M4 selection |

## Prompt for a fresh session

**If unfinished**

> Read `plan/05-dpo-and-grpo.md` and `plan/handoffs/05-dpo-and-grpo.md`. Verify the last checkpoint and continue the first unfinished step of Plan 05. Update the handoff with measured results, open issues and the next exact action before stopping.

**For Plan 06 after the required checks pass**

> Read `plan/handoffs/05-dpo-and-grpo.md` first, then `plan/06-export-and-release.md` and its handoff. Verify the prerequisite evidence and implement Plan 06 only. Continue independent work if a prerequisite is blocked. Update the Plan 06 handoff before ending the session.
