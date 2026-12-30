# Handoff 06 · Export and release

[Execution plan](../06-export-and-release.md) · [Previous handoff](05-dpo-and-grpo.md) · [Original roadmap](../01-foundation-and-cloud.md)

**Status — BLOCKED on inputs. The code and offline proofs of 06A–06F are complete. Nothing was merged, scored or published, because no adapter has been selected, no dataset exists and the suite is provisional.**

**Last updated 2026-12-31 (Asia/Kolkata), Claude Code**

**Next action — none in this plan until M4, M5 or M6 has selected an adapter. Then copy its pins into `configs/export/<model>.yaml` and follow "Restore and verify". The models are independent: the 31B only needs M4.**

This is the working record for this plan. Replace pending fields with observations as work proceeds. Use `IN PROGRESS`, `BLOCKED` or `COMPLETE` for execution status. Record scientific targets separately as met, missed or unmeasured. An unsuccessful experiment can still have a complete reproducible record. A dash means no evidence recorded.

## Checkout and input identity

- **Uncommitted.** Working tree on top of `ff28891` on `main`, together with the uncommitted work of the xLAM decision and of Plan 05, which was there before.
- Handoffs 01 to 05 read. The baseline before the work: 1,290 CPU tests passed, as recorded.
- `uv.lock` is unchanged. Python 3.12.16. llama.cpp `b13729` (`a7309679fed9`) and llm-compressor 0.15.0. **Both images must be rebuilt**: they have new packages and tools, not only new code.
- New: `packages/export/` (scripts, see its README), `temper_eval.exports`, `stages` and `servercheck`, `configs/export/`, `configs/eval/exports.yaml`, `stages.yaml` and `trained.yaml`, `configs/data/sources.yaml`, 19 job files, `infra/docker/install_llama_cpp.py`. Changed: `disk_gb` in job files, the idle check, `BranchStore.pinned`. Decisions: [0008](../../docs/adr/0008-export.md).

## Verify inherited inputs

Check each dependency before using it. Record the revision you actually loaded, how you checked it and which steps a mismatch affects. Continue work that has no dependency on a missing input.

| Source | Input to verify | Actual identity and check |
| --- | --- | --- |
| [Handoff 01](01-foundation-and-cloud.md) | Image versions, CPU capacity, recovery and final cost ledger | No registry digests, no credentials, $0 spent. Modal has a price for the CPU merge, RunPod has none. Blocks every job |
| [Handoff 02](02-sandbox-and-evaluation.md) | Suite hashes, scoring runtime and reference comparisons | `m1-1d046190b4d4`, still provisional. 300 test and 100 heldout tasks joined with the 14 builds. No base has been scored |
| [Handoff 03](03-data-engine-and-dataset.md) | Dataset commit, license evidence, calibration eligibility and audit | No v0.1 and no audit. Licenses of the three public sources read again on 2026-12-27. Blocks calibration and the dataset card |
| [Handoff 04](04-training-math-and-sft.md) | 31B SFT and the two parent lineages, base weights and tokenizer digests | **No adapter exists.** Tensor names, shapes and sizes of all three bases were read at their pinned revisions and fit the merge |
| [Handoff 05](05-dpo-and-grpo.md) | DPO and GRPO adapter revisions, composition order and missed targets | **No adapter exists.** Its rule is enforced: only the last adapter is merged |

## Progress and evidence

For every row give the latest result, exact command or test selector, exit status and a durable log or artifact reference. Distinguish fake, local and live checks. For a skipped check record the reason.

| Work item | Result | Command and exit status | Proof or failure detail |
| --- | --- | --- | --- |
| [06A](../06-export-and-release.md#06a-build-an-artifact-register-with-unambiguous-parents) · Candidate ancestry and 14 scored artifact IDs | Complete offline. All 14 builds are `missing`, with the reason | `uv run pytest tests/export/test_register.py`, exit 0 | [release.json](../../docs/results/m7/release.json). It cannot be loaded with a broken ancestry |
| [06B](../06-export-and-release.md#06b-rehearse-the-merge-without-loading-a-production-model) · Independent merge and clean-load proof | Complete on toys of all three architectures. **No real merge** | `uv run pytest tests/export/test_merge.py`, and `python -m pytest tests/export` in the parity environment, exit 0 | Bit for bit what PEFT computes. [Tolerance](../../docs/results/m7/merge-tolerance.json) |
| [06C](../06-export-and-release.md#06c-prove-one-small-export-through-every-runtime) · Quantized derivatives and calibration | Every format built and served for all three toys. **No real build, no calibration set** | `tests/rehearse_export.py build` in the training image plus the `export` packages, `infra/docker/check_exports.py` in the serving image, exit 0 | [toy-exports.json](../../docs/results/m7/toy-exports.json) |
| [06D](../06-export-and-release.md#06d-automate-the-template-and-scoring-checks) · Runtime templates, matrix completeness and tolerance | Complete. Ten prompts per model equal in vLLM and llama-server. **Nothing scored** | `uv run pytest tests/export/test_matrix.py tests/evalkit/test_servercheck.py`, exit 0 | The plan's four number examples give pass, miss, pass, miss |
| [06E](../06-export-and-release.md#06e-generate-the-report-from-a-clean-checkout) · Report, cards, source rights and staging | Generators and checks complete. **Every number is unmeasured** | `uv run pytest tests/export/test_cards.py tests/evalkit/test_stages.py`, exit 0 | [stages.csv](../../docs/results/m7/stages.csv), [exports.csv](../../docs/results/m7/exports.csv) |
| [06F](../06-export-and-release.md#06f-rehearse-interruption-and-complete-the-final-handoff) · Release verification, cost closeout and maintenance | Interruption rehearsed on a local store and a fake Hub. **Nothing staged or published** | `uv run pytest tests/export/test_publish.py tests/export/test_build.py`, exit 0 | A lost reply makes no second commit, and a tag never moves |

## Artifacts for the next session

The third column contains proposed locations. Fill the last column with the actual paths or immutable remote revisions, checksums and measured values. Keep raw private data, secret values and signed URLs out of this document.

| Item | Record these details | Planned location | Actual evidence |
| --- | --- | --- | --- |
| Ancestry | Three selected candidates, original bases, composition order and withheld or exploratory revisions | `docs/results/m7/release.json` | Present without revisions. `register.py` rewrites it, and a test fails if it is out of date |
| Merge proof | Three loader commands, dtype, model equivalence and peak host RAM | `docs/results/m7/merges/` | Absent. A job leaves `merge-<model>.json` in its records |
| Builds | 14 artifact statuses, converter pins, calibration digests, checksums and runtime probe results | `docs/results/m7/release.json` | None built. Converter pin in `configs/export/llama_cpp.json` |
| Scoring | 5,600 greedy keys, 28 result rows, 12 tolerance decisions, missed formats and regression traces | `docs/results/m7/exports.csv` | 0 of 5,600. 28 rows and 12 decisions, all `incomplete`. Changed outcomes go to `tolerance.json` |
| Report | Eight stage rows, scientific targets reached or missed, total GPU hours and full cost | `docs/results/m7/stages.csv` | Eight rows, all unmeasured. 0 GPU hours, $0 |
| Publication | Model, dataset and write-up URLs, immutable revisions, visibility, withheld files and clean-reader test | `docs/results/m7/release.json` | Nothing published |
| Maintenance | Last valid release, rollback instructions, known limitations, affected downstream artifacts and next review | `docs/results/m7/` | No release. `register.py` names builds that were made from a replaced parent |

## Restore and verify

Run `uv run pytest tests/export tests/evalkit`. Verify staged or published revisions against the release manifest before invoking a build, upload or tag operation. Reproduce a recorded greedy result and the corresponding tolerance decision. Check model card commands in a clean cache.

From the repository root, with `UV_PROJECT_ENVIRONMENT` on the Linux disk. The parity environment is `~/.cache/temper/venv-parity` on this machine.

```bash
uv run pytest -n auto                                                           # 1546 passed, 14 skipped
~/.cache/temper/venv-parity/bin/python -m pytest -n 4 tests/train tests/export  # 592 passed, 2 skipped

# For each model, once its adapter is selected. E4B is the smallest, so it goes first.
# Copy step, revision and adapter_sha256 of every adapter into configs/export/<model>.yaml.
uv run python packages/export/calibration.py --config configs/export/gemma4_e4b.yaml  # prints one pin
# Commit, rebuild and push both images, then:
uv run temper-cloud run configs/jobs/export_gemma4_e4b.yaml --provider runpod
uv run python packages/export/publish.py record <staged.json from the job's records>
uv run temper-cloud serve configs/jobs/exports/e4-q4.yaml                             # one build at a time
uv run temper-eval check-server --prompts configs/export/prompts/gemma-4-e4b.json
uv run temper-eval run --matrix configs/eval/exports.yaml --run-id e4-q4 --greedy-only

# The reference builds e4-bf16, m14-bf16 and g31-fp8 need all attempts: leave out --greedy-only.
uv run python packages/export/register.py
uv run temper-eval report --stage release
uv run python packages/export/cards.py
```

- The images only contain what is committed, and a job reads its pins from there. Recording staged builds therefore needs another commit and another serving image before they can be served.
- The 31B has two jobs: `merge_gemma4_31b.yaml` on Modal's CPUs, and `quantize_gemma4_31b.yaml` on a GPU.
- The first new result will be `merge-gemma-4-e4b.json` with `equal_to_peft` and a `status`.
- No provider job was created. The local check containers are gone.
- 0 rented GPU hours, $0. The build jobs may cost at most $21 together, and each of the 14 serving jobs $3. The plan expects about 2 GPU hours for the builds.

## Decision for the next session

Distinguish locally built, staged, published and independently downloaded artifacts. List each missing scientific or publication target explicitly. Close out confirmed costs and record a reproducible maintenance action if any follow-up remains.

- Met: the offline checks above. Unmeasured: the 12 tolerance decisions, all eight stage rows, three reward-hacking reports, every size, time and memory number. Missed: none.
- Built, staged, published or downloaded by a reader: none.
- Can start now: nothing that needs a model. The chain is owner setup ([Handoff 01](01-foundation-and-cloud.md#owner-setup)), base scores, frozen suite, v0.1, `sft-v1`, SFT, then DPO and GRPO.
- **Decided by the owner on 2026-12-27.** The rows of our own teacher are MIT. `configs/engine/v0.1.yaml` writes it into every row.
- xLAM's "research purposes only" does not keep a research model private. The cards pass the note on. Publishing stays a separate step that the owner takes.
- **For the owner to do:** create the public repositories. No script creates one or changes who can see it.
- **The changed Dockerfiles have not been built.** `build.sh` only accepts committed files. Their parts were tried one by one: the six packages on top of the old training image, and the llama.cpp installer with both downloads.
- Unverified until a real card runs it: memory of llama-server with 4 or 8 slots, AWQ of the 31B, which needs about 80 GB of main memory (Modal is configured for 32), FP8 kernels on an L40S, and all job limits.
- Known gaps: the release upload was only tried against fakes. The write-up itself does not exist, because there are no results. `selection.json` still has no command (Plan 04).
- Deviations: `gguf.py` is `to_gguf.py`. The merge edits the weight files directly. There is one job per model instead of one per script. Details in ADR 0008.
- First unfinished step: 06A with a real adapter. Open `configs/export/gemma4_e4b.yaml`. Done when `register.py` shows its adapters as `built`.

## Session history

Append one entry per session. Keep the summary above current and preserve earlier failures and decisions below. Use `N/A` with a reason for genuinely inapplicable fields.

| Date and owner | Revision | Steps attempted | Outcomes and evidence | Next action |
| --- | --- | --- | --- | --- |
| 2026-12-31, Claude Code | On top of `d8accdd`, see `git log` | 06D, 06E review fixes | A build that is marked `unavailable` in `staged.json` keeps its reason in the tables and no longer breaks the reports of the others. `serve.py` names a downloaded build only when it is complete. The tables of `docs/results/m7` were written again for the new suite ID. CPU suite: 1,657 passed, 17 skipped. Parity environment, `tests/train tests/export`: 645 passed. `ruff check .`, `ruff format --check .`, `uv lock --check`, `temper-cloud reconcile` and `tests/gpu_preferences.py` (`dpo` and `grpo`, in the training image, same losses as recorded) exited 0. No live jobs or spend. | Unchanged |
| 2026-12-27, Codex | Uncommitted on `ff28891` | 06A, 06D–06F review fixes | Staging preserves and checks merge ancestry, including carried lineage on quantized builds. Rebuild older pins lacking lineage. `tests/export/test_publish.py` covers vocabulary checks, Hub metadata and release conflicts. Local scan of cached Gemma 31B, E4B and Ministral tokenizer assets passed (exit 0). `uv run --no-sync python packages/export/register.py` regenerated `docs/results/m7/release.json` (exit 0, 14 unbuilt artifacts with tested loader commands). No live upload or real merge because the adapters are unselected. CPU `uv run --no-sync pytest -n auto` exited 0 (1,580 passed, 14 skipped). `~/.cache/temper/venv-parity/bin/python -m pytest -n 4 tests/train tests/export` exited 0 (632 passed, one PyTorch warning). `uv run --no-sync temper-cloud reconcile` exited 0. No live jobs or spend. | Once selected, pin the first model in `configs/export/` and rerun `packages/export/register.py`. |
| 2026-12-27, Cursor | Uncommitted review fixes | None. Review repairs | `serve.py` refuses to start without `VLLM_API_KEY`. Parity export tests passed in the 622-test run | Unchanged |
| 2026-12-27, Claude Code | Uncommitted, on `ff28891` | 06A to 06F without a model | 1,546 CPU and 592 parity tests pass, 15 toy builds through the real converters and servers. Nothing merged, scored or published, no spend | A selected adapter |

## Prompt for a fresh session

**If unfinished**

> Read `plan/06-export-and-release.md` and `plan/handoffs/06-export-and-release.md`. Verify the last checkpoint and continue the first unfinished step of Plan 06. Update the handoff with measured results, open issues and the next exact action before stopping.

**For a maintenance session**

> Read `plan/handoffs/06-export-and-release.md` and `plan/06-export-and-release.md`. Verify the published revisions and open issues before working on the recorded maintenance item. Preserve the previous evidence if a new release is needed.
