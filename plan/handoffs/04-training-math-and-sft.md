# Handoff 04 · Training math and SFT

[Execution plan](../04-training-math-and-sft.md) · [Previous handoff](03-data-engine-and-dataset.md) · [Next plan](../05-dpo-and-grpo.md)

**Status — 04A COMPLETE. 04B complete except for the SmolLM3 curves. 04C and 04D tooling complete, no real mixture and no real weights yet. 04E and 04F BLOCKED on the owner setup in [Handoff 01](01-foundation-and-cloud.md#owner-setup), the v0.1 dataset and the M1 baselines.**

**Last updated 2026-12-31 (Asia/Kolkata), Claude Code**

**Next action — after the owner setup, rebuild and push the training image and run `configs/jobs/curve_smollm3.yaml`.**

This is the working record for this plan. Replace pending fields with observations as work proceeds. Use `IN PROGRESS`, `BLOCKED` or `COMPLETE` for execution status. Record scientific targets separately as met, missed or unmeasured. An unsuccessful experiment can still have a complete reproducible record. A dash means no evidence recorded.

## Checkout and input identity

- Branch `main` on top of `39e8cd2`. The implementation is the commit "Add the training math, mixtures and the SFT trainer", the evidence is the one after it. Both are pushed.
- Handoffs 01, 02 and 03 read. Suite `m1-1d046190b4d4` (since 2026-12-31) is still provisional. `data/imports-v1` has the recorded manifest digest `9ba839b9…5442b3`. `data/imports-v2` adds xLAM.
- `uv sync --locked`, Python 3.12.16, `uv.lock` SHA-256 `a64bdff46d41452d18d8fe12d8e09a65b9c8b63370383dc7430550e269905de5`. Only workspace metadata changed: `temper-train` now declares `jinja2`, `pyyaml` and `tokenizers`. The package list of the training image is unchanged, but its code is old, so rebuild it.
- `temper_train`: `scratch/`, `data/` (`families`, `render`, `masking`, `collate`, `mix`, `rows`), `config`, `models`, `sft`, `qualify`. `temper_eval.selection`. `configs/train/`, six jobs. Commands `parity`, `curve`, `mix`, `publish`, `inspect`, `qualify`, `sft` and `temper-eval compare`. Decisions: [0006](../../docs/adr/0006-training-math-and-sft.md).

## Verify inherited inputs

Check each dependency before using it. Record the revision you actually loaded, how you checked it and which steps a mismatch affects. Continue work that has no dependency on a missing input.

| Source | Input to verify | Actual identity and check |
| --- | --- | --- |
| [Handoff 01](01-foundation-and-cloud.md) | Training image, recovery trace and active spending limits | The `8a17a50` image runs on the local GPU and is in no registry. No recovery trace from a provider. Blocks 04B curves, 04D on real weights, 04E |
| [Handoff 02](02-sandbox-and-evaluation.md) | Baseline scorecards, parser revisions and suite hashes | Parsers version 1, used to check every target. No scorecards, suite provisional. Blocks the real mixture and 04F |
| [Handoff 03](03-data-engine-and-dataset.md) | Verified dataset commit, import pools, audit decision and curve sample | Import pools and the 1,000 curve rows verified by digest. No v0.1. Blocks the real mixture |

## Progress and evidence

For every row give the latest result, exact command or test selector, exit status and a durable log or artifact reference. Distinguish fake, local and live checks. For a skipped check record the reason.

| Work item | Result | Command and exit status | Proof or failure detail |
| --- | --- | --- | --- |
| [04A](../04-training-math-and-sft.md#04a-lock-down-the-scratch-modules-before-touching-a-large-model) · Manual LoRA fixture and PEFT gradients | Complete | `python -m pytest tests/train/scratch` in the parity environment, exit 0 | Error 0 against PEFT. Injected layers checked on the four real architectures without weights |
| [04B](../04-training-math-and-sft.md#04b-prove-alignment-clipping-and-normalization) · Masked DPO and GRPO parity, SmolLM3 curves | Parity, gradchecks and derivation complete. **Curves not run**, no 48 GB card | `temper-train parity`, exit 0 | [M3 summary](../../docs/results/m3/README.md). The curve tool is rehearsed with a toy model only |
| [04C](../04-training-math-and-sft.md#04c-materialize-exact-examples-and-family-specific-masks) · Immutable mixtures, subsets and render snapshots | Code, masks and fixtures complete. **No real mixture** | `uv run pytest tests/train/data`, exit 0. `temper-train mix --config configs/train/sft-v1.yaml`, exit 2, as it should | [Rendering](../../docs/results/m4/rendering.json) matches vLLM. The [rehearsal](../../docs/results/m4/mix-rehearsal.json) found a quota conflict |
| [04D](../04-training-math-and-sft.md#04d-qualify-the-trainer-on-one-device) · Trainer qualification, memory and restore proof | Restore proven on CPU and with Unsloth on toy models. **Real weights not run**, so memory, overfitting and speed are unmeasured | `python -m pytest tests/train/test_sft_resume.py tests/train/test_qualify.py` in the parity environment, exit 0 | [Toy training](../../docs/results/m4/toy-training.json), error 0 after a stop. `temper-train qualify` is ready |
| [04E](../04-training-math-and-sft.md#04e-schedule-checkpoints-by-global-progress) · Three SFT runs and two E4B ablations | Not run. Five configurations and jobs exist | `temper-cloud run <job> --provider local --dry-run`, exit 0 for each | Milestones match the plan: `tests/train/test_config.py` |
| [04F](../04-training-math-and-sft.md#04f-deliver-a-reproducible-checkpoint-decision) · Dev selection, paired scores and parent transfer | Not run. Rule, file format and gates are tested with made-up results | `uv run pytest tests/evalkit/test_selection.py`, exit 0 | No command writes `selection.json` yet, and there are no serving jobs for adapters |

## Artifacts for the next session

The third column contains proposed locations. Fill the last column with the actual paths or immutable remote revisions, checksums and measured values. Keep raw private data, secret values and signed URLs out of this document.

| Item | Record these details | Planned location | Actual evidence |
| --- | --- | --- | --- |
| Math | Worst error by module, gradient checks, trainer versions, derivation and curve artifact paths | `docs/results/m3/parity.json` | Present, 498 comparisons. Worst: LoRA 0, DPO 9.5e-07, GRPO 3.0e-04. Curves absent |
| Mix | Parent revision, ordered digests for 8k, 6k and both 4k lists, counts, eligibility changes | `data/sft-v1/` | Absent. Definitions in `configs/train/sft-v1.yaml` and `sft-v1-noxlam.yaml` |
| Masks | Tokenizer and template digests, special tokens, cache flags and fixture locations | `tests/train/data/` | Pins in `configs/train/families.yaml`. Real token IDs in `tests/train/fixtures/rendered.json` |
| 31B SFT | Original bf16 base, QLoRA settings, selected adapter revision, merge and serving requirements | `docs/results/m4/selection.json` | Absent |
| Ministral SFT | Base revision, dequantization, adapter ID, M5 policy loading command and dev trace | `docs/results/m4/selection.json` | Absent |
| E4B SFT | Base, adapter ID, 2k/4k/8k revisions, ablations and M6 load settings | `docs/results/m4/selection.json` | Absent |
| Stage scores | Six success deltas and CIs, three strict IFEval changes, pass^3 baselines and missed targets | `docs/results/m4/comparisons.json` | Absent, all unmeasured |

## Restore and verify

Run `uv run pytest tests/train/scratch tests/train/data tests/train/test_sft_resume.py`. Verify the recorded mix order and selected checkpoint manifests before loading an adapter. For an unfinished run, restore its original global schedule and check the next row and LR before continuing.

From the repository root, with `UV_PROJECT_ENVIRONMENT` on the Linux disk. The parity environment is `~/.cache/temper/venv-parity` on this machine.

```bash
uv run pytest -n auto                                              # 1113 passed, 10 skipped
~/.cache/temper/venv-parity/bin/python -m pytest -n 4 tests/train  # 226 passed, 1 skipped
~/.cache/temper/venv-parity/bin/temper-train parity                # "passed": true, 498 comparisons

# After the owner setup, from a clean commit
infra/docker/build.sh train                                        # then push, and record the digest
export TEMPER_DATA_REPO=<namespace>/temper-data
uv run temper-train publish data/imports-v1
uv run temper-cloud run configs/jobs/curve_smollm3.yaml --provider runpod

# After v0.1 is sealed and the suite is frozen
uv run temper-train mix --config configs/train/sft-v1.yaml  # prints the order digests
uv run temper-train publish data/sft-v1
uv run temper-train inspect --config configs/train/sft_gemma4_e4b.yaml
```

- Before `mix`, pin `parent.manifest_sha256`. Before `sft`, pin `data.order_sha256` in each run. Both commands refuse to start without the pin.
- Put `temper-train qualify --config <run>` in a job of its own before each first run. No such job file exists yet.
- The skipped tests are 9 that need the parity libraries, 1 that needs live providers, and in the parity environment 1 that needs the engine libraries.
- No remote state exists. The first new result will be the two SmolLM3 traces with 125 updates each.
- No provider job was created. `temper-cloud reconcile` exits 0. The local check containers are gone.
- 0 rented GPU hours, $0. The job files allow $2 for the curves and $26 for the five runs together, as upper limits.

## Decision for the next session

Hand the 31B SFT artifact directly to Plan 06. Plan 05 needs two independent SFT parents, their exact bases and dev trace fixtures. Name any parent that missed a target and distinguish exploratory continuation from an accepted result.

- Met: parity within 1e-3, gradchecks, derivation, exact continuation on toy models, rendering equal to the server. Unmeasured: the curves and everything about a trained model. Missed: none.
- Can start now: Plan 05 arithmetic. The scratch DPO and GRPO modules and their conventions are verified.
- **Decided by the owner on 2026-12-27.** The v0.1 quotas are raised to 23% direct answers and 16% recoveries. This is a personal research project, so xLAM may be used, and the runs use `sft-v1` again. `sft-v1-noxlam` stays as the fallback.
- xLAM is downloaded and imported as part of `data/imports-v2`. The rehearsal of `sft-v1` with its real rows meets every minimum.
- Blocked: the curves (card), the mixture (v0.1, frozen suite), all training and scoring.
- Three library defaults would have damaged runs without an error: Gemma's token weighting, hidden NaN losses and Unsloth's float16 fallback. Details in ADR 0006. **Plan 05 must check the same three in the DPO and GRPO trainers.**
- TRL's DPO collator scores tool results. Plan 05 must supply the mask.
- `runpod.container_disk_gb` is now 120. The weights of the 31B are 62.5 GB and did not fit in 60. This also affected its baseline and the fallback teacher.
- Since Plan 05, `temper-eval serve-adapter` serves the checkpoint that a config pins under `parent`. A job for the SFT checkpoints can copy `configs/jobs/sample_ministral3_14b.yaml`.
- Not implemented: a job for `qualify`, serving jobs for adapters, a command that writes `selection.json`, and logging of 20 generations per evaluation.
- **Correction from Plan 06.** The rendering check of 04C used vLLM's tokenizers, not its server. For Gemma the server adds a space after the system prompt, unless it runs with `--chat-template-content-format string`. All jobs set it now.
- Since Plan 06, `configs/eval/trained.yaml` and `configs/jobs/serve_sft_gemma4_e4b.yaml` exist. An SFT checkpoint can be scored once its pins are in `configs/export/<model>.yaml`.
- 04B, the curves. Open `configs/jobs/curve_smollm3.yaml`. Done when `docs/results/m3/` holds both raw traces, `curve.json` and `curve.svg` from SmolLM3 3B, and `first_differing_input` is null.

## Session history

Append one entry per session. Keep the summary above current and preserve earlier failures and decisions below. Use `N/A` with a reason for genuinely inapplicable fields.

| Date and owner | Revision | Steps attempted | Outcomes and evidence | Next action |
| --- | --- | --- | --- | --- |
| 2026-12-31, Claude Code | On top of `d8accdd`, see `git log` | 04C, 04E review fixes | One bad reply of the Hub no longer ends a paid run (`tests/engine/test_remote.py`, `tests/train/test_checkpoint.py`). Checkpoints need a private repository. A dataset gets its name only when its download is complete. The commands now import Unsloth before transformers, as `tests/gpu_training.py` always did. Before, `temper-train sft`, `dpo` and `grpo` loaded transformers first. A startup error is no longer hidden by an `UnboundLocalError`. CPU suite: 1,657 passed, 17 skipped. Parity environment, `tests/train tests/export`: 645 passed. `ruff check .`, `ruff format --check .`, `uv lock --check`, `temper-cloud reconcile` and `tests/gpu_preferences.py` (`dpo` and `grpo`, in the training image, same losses as recorded) exited 0. No live jobs or spend. | Unchanged. The training image needs the rebuild that was already due |
| 2026-12-27, Codex | Uncommitted on `ff28891` | 04F review fixes | Trained runs retain the selected adapter chain for the comparison with merged builds. `tests/evalkit/test_stages.py` checks that the SFT parent matches. No actual SFT selection or GPU run occurred because the prerequisites are pending. CPU `uv run --no-sync pytest -n auto` exited 0 (1,580 passed, 14 skipped). `~/.cache/temper/venv-parity/bin/python -m pytest -n 4 tests/train tests/export` exited 0 (632 passed, one PyTorch warning). `uv run --no-sync temper-cloud reconcile` exited 0. No live jobs or spend. | After setup and image qualification, run `configs/jobs/curve_smollm3.yaml`. |
| 2026-12-27, Cursor | Uncommitted review fixes | None. Review repairs | `load_records` refuses a held-out trajectory. `uv run pytest tests/train/data/test_mix.py`: passed | Unchanged |
| 2026-12-27, Claude Code | See `git log` | 04A, 04B without curves, tooling of 04C, 04D and 04F, configurations of 04E | 1,113 CPU tests and 226 parity tests pass. Nothing trained, no spend | Owner setup, SmolLM3 curves |

## Prompt for a fresh session

**If unfinished**

> Read `plan/04-training-math-and-sft.md` and `plan/handoffs/04-training-math-and-sft.md`. Verify the last checkpoint and continue the first unfinished step of Plan 04. Update the handoff with measured results, open issues and the next exact action before stopping.

**For Plan 05 after the required checks pass**

> Read `plan/handoffs/04-training-math-and-sft.md` first, then `plan/05-dpo-and-grpo.md` and its handoff. Verify the prerequisite evidence and implement Plan 05 only. Continue independent work if a prerequisite is blocked. Update the Plan 05 handoff before ending the session.
