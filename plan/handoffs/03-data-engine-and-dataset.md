# Handoff 03 · Data engine and dataset

[Execution plan](../03-data-engine-and-dataset.md) · [Previous handoff](02-sandbox-and-evaluation.md) · [Next plan](../04-training-math-and-sft.md)

**Status — 03A–03D COMPLETE. 03E BLOCKED on the owner setup in [Handoff 01](01-foundation-and-cloud.md#owner-setup). 03F complete except for the real dataset.**

**Last updated 2026-12-31 (Asia/Kolkata), Claude Code**

**Next action — after the owner setup, serve `configs/jobs/teacher.yaml` and run the 45-attempt pilot (commands below). Read its raw replies before anything else. The real campaign also needs the frozen M1 suite and refuses to start without it.**

This is the working record for this plan. Replace pending fields with observations as work proceeds. Use `IN PROGRESS`, `BLOCKED` or `COMPLETE` for execution status. Record scientific targets separately as met, missed or unmeasured. An unsuccessful experiment can still have a complete reproducible record. A dash means no evidence recorded.

## Checkout and input identity

- Branch `main`. The implementation is the commit "Add the data engine, importers and release tooling", the evidence is the one after it. The remote is the public repository [shreyasnarahari/temper-finetuning](https://github.com/shreyasnarahari/temper-finetuning).
- Handoffs 01 and 02 read. The sandbox was untouched. Since 2026-12-31 the suite is `m1-1d046190b4d4`, see Handoff 02.
- `uv sync --locked`, Python 3.12.16, `uv.lock` SHA-256 `00bb3c1c27d2e7d7857df4f83a8d1ecb53921bc5bfbe252f9c2e7ba9391750eb`. Only workspace metadata changed: `temper-engine` now declares `huggingface-hub` and `pyyaml`, `temper-train` declares `temper-engine`. No package version moved. The `8a17a50` serving image can still serve the teacher. Rebuild the training image before M4.
- `temper_engine` (`campaign`, `graph`, `nodes/`, `store`, `quotas`, `similarity`, `overlap`, `snapshots`, `release`, `importers/`), `configs/engine/`, `configs/data/imports.yaml`, two teacher jobs. The branch store moved from `temper_train.store` to `temper_engine.remote`. Decisions: [0005](../../docs/adr/0005-data-engine.md).

## Verify inherited inputs

Check each dependency before using it. Record the revision you actually loaded, how you checked it and which steps a mismatch affects. Continue work that has no dependency on a missing input.

| Source | Input to verify | Actual identity and check |
| --- | --- | --- |
| [Handoff 01](01-foundation-and-cloud.md) | Teacher deployment, private Hub storage and spending limits | None exists yet. `HF_TOKEN`, `RUNPOD_API_KEY` and `VLLM_API_KEY` are not set, no image is in a registry and the Hub repositories are null. Blocks 03E and the upload in 03F |
| [Handoff 02](02-sandbox-and-evaluation.md) | Frozen split hashes, replay fixture and overlap index | Hashes, replay and index load and match. The suite is **provisional**, not frozen. Blocks the v0.1 campaign, not the pilot |

## Progress and evidence

For every row give the latest result, exact command or test selector, exit status and a durable log or artifact reference. Distinguish fake, local and live checks. For a skipped check record the reason.

| Work item | Result | Command and exit status | Proof or failure detail |
| --- | --- | --- | --- |
| [03A](../03-data-engine-and-dataset.md#03a-pin-one-campaign-before-starting-a-server) · Campaign configuration and frozen inputs | Complete | `uv run pytest tests/engine/test_store.py`, exit 0 | `fake.yaml`, `pilot.yaml` and `v0.1.yaml` in `configs/engine/`. Speed settings stay out of the digest. A shared mount, a provisional suite, a prohibited or unpinned teacher and `pr_review` are refused |
| [03B](../03-data-engine-and-dataset.md#03b-construct-the-smallest-reproducible-graph) · Six-attempt graph and duplicate audit replay | Complete | `uv run pytest tests/engine/test_graph.py tests/engine/test_nodes.py`, exit 0 | 6 attempts, 5 scored, 3 verified, 1 duplicate, 2 kept, 2 failed, 1 infrastructure failure. Same result in any completion order and in a fresh process |
| [03C](../03-data-engine-and-dataset.md#03c-validate-local-persistence-at-every-crash-boundary) · Fault injection and cold restore | Complete with real SIGKILLs. Uploads tested on a local store and a fake Hub only | `uv run pytest tests/engine/test_recovery.py`, exit 0 | [recovery.json](../../docs/results/m2/recovery.json): 8 of 8 interruptions and a lost disk end like the control |
| [03D](../03-data-engine-and-dataset.md#03d-test-selection-math-imports-and-provenance) · Quotas, contamination and source accounting | Complete, with xLAM since 2026-12-27 | `uv run pytest tests/importers tests/engine/test_quotas.py tests/engine/test_similarity.py`, exit 0. `uv run temper-engine validate --version imports-v2`, exit 0 | [imports.json](../../docs/results/m2/imports.json): 15,000 real rows selected from 197,445, all accounted for |
| [03E](../03-data-engine-and-dataset.md#03e-execute-a-measured-pilot-and-the-real-audit) · Teacher pilot, generation and independent audit | Not run. No teacher, no audit, 0 of 6,000 rows | `uv run temper-engine run --config configs/engine/pilot.yaml` exits 2, as it should without an endpoint | Rehearsed: [6,000 scripted rows](../../docs/results/m2/rehearsal.json), and 45 attempts against a local vLLM server with a random model |
| [03F](../03-data-engine-and-dataset.md#03f-seal-a-dataset-another-session-can-load) · Private dataset freeze and clean download | Tooling complete. No real version exists | `uv run pytest tests/engine/test_release.py`, exit 0 | A missing shard, a changed verdict and a repeated ID each fail by name. A 23,561-row rehearsal release validates in 17 s |

## Artifacts for the next session

The third column contains proposed locations. Fill the last column with the actual paths or immutable remote revisions, checksums and measured values. Keep raw private data, secret values and signed URLs out of this document.

| Item | Record these details | Planned location | Actual evidence |
| --- | --- | --- | --- |
| Campaign | ID, sanitized config digest, teacher revisions, graph thread, next missing key and audit block | `configs/engine/v0.1.yaml` | `configs/engine/v0.1.yaml`, not started. Teacher `google/gemma-4-26B-A4B-it` at `4d7ae498…`, fallback `google/gemma-4-31B-it` at `842da379…`, weight digests in the file |
| Recovery | Local storage location, last consistent snapshot revision, watermarks and fault test results | `docs/results/m2/recovery.json` | Store: `~/.cache/temper/engine/<campaign>/` or `TEMPER_ENGINE_STORE`, never under `/mnt`. No snapshot of a real campaign exists |
| Training data | Private dataset repo, tag, exact commit, shard checksums, accepted count and distinct task count | `data/v0.1/manifest.json` | Absent |
| Quality | Rejected by reason, duplicates, policy and tag counts, max template share, audit numerator and denominator | `docs/results/m2/` | Import accounting and overlap in `imports.json`. No Temper row has been generated or audited |
| Public pools | Clean counts, licenses, quarantines, 1,000 curve IDs, 800/800/1,600 SFT availability and preference supply | `docs/results/m2/eligibility.json` | Present. `data/imports-v2/` for v0.1, manifest SHA-256 `73284b16…a819e`, with 3,000 xLAM rows. `data/imports-v1/` for the M3 curve. Both on this machine, git-ignored, manifest SHA-256 `9ba839b9…5442b3`. When2Call 3,000 and 3,000 preferences, Toucan 6,000. The 1,000 M3 rows in fixed order: `data/imports-v1/curve/when2call_sft.json`, SHA-256 `ad1e08d6…86ca14` |
| Runtime | Teacher throughput, kept per hour, fallback templates and server teardown evidence | `docs/results/compute.csv` | Unmeasured, 0 billed seconds |

## Restore and verify

Run `uv run pytest tests/engine tests/importers` first. For an interrupted campaign restore the paired SQLite snapshot, verify the watermark and pending audit, then resume the recorded thread. For a frozen campaign run `uv run temper-engine validate --version v0.1` against a clean download without starting a teacher.

From the repository root, with `UV_PROJECT_ENVIRONMENT` on the Linux disk:

```bash
uv run temper-engine run --config configs/engine/fake.yaml --resume   # ends with "complete", 100 rows
uv run temper-engine validate --version imports-v2                    # 15000 rows in 9 files

# After the owner setup
uv run temper-cloud serve configs/jobs/teacher.yaml --provider modal
export TEMPER_LLM_BASE_URL=... TEMPER_LLM_MODEL=teacher-gemma4-26b-fp8 VLLM_API_KEY=...
export TEMPER_DATA_REPO=<namespace>/temper-data
uv run temper-engine run --config configs/engine/pilot.yaml --resume  # ends with "tasks_exhausted", 45 attempts
uv run temper-engine status --config configs/engine/pilot.yaml
uv run temper-cloud stop teacher
```

- `run` exits 0 when complete, 3 when a person must audit, 4 when paused, 5 when a stop rule applied, 2 when refused. At an audit it prints the sheet and the form. Pass the form to `temper-engine decide`, then `run --resume`.
- To rebuild the imports, download the files named in `configs/data/imports.yaml` (1.6 GB) and run `uv run temper-engine import-data --raw <directory>` into a new directory. This machine has them in `~/.cache/temper/raw`.
- `restore` needs an empty campaign directory. It takes the newest snapshot that passes its checksums.
- No provider job was created and no upload was made. Local check containers are gone. `temper-cloud reconcile` exits 0.
- 0 GPU hours, $0. `teacher.yaml` is limited to 4 hours and $10, the fallback to 2 hours and $5.

## Decision for the next session

M3 arithmetic can start on CPU. Its curve comparison needs the 1,000 vetted rows. Production SFT depends on audited data, clean imports and the M1 baselines. If only a source pool is short, name the exact mix affected and keep the other outputs available.

- Met: recovery without duplicates, quota arithmetic, split and provenance guards, import accounting. Unmeasured: everything about the teacher, the 6,000 rows and the 90% audit.
- **Can start now:** M3 arithmetic, and the M3 curve with the 1,000 fixed When2Call rows.
- **Cannot start:** production SFT. It needs v0.1, the frozen suite and the M1 baselines.
- **xLAM is included since 2026-12-27.** The owner accepted its terms, for personal research only. `configs/data/imports-v2.yaml` pins the file, and `release` takes `data/imports-v2` by default. The rows of `imports-v1` are unchanged in it.
- **Changes for Plan 04.** When2Call holds refusals and questions but no direct answers, so the 800-row slice cannot supply them. Direct answers must come from Temper's no-call rows. Decide on both before building `sft-v1`.
- **Changes for Plan 05.** Imported preferences keep the source's choice and name both behaviors, but have no `PreferencePair.reason`. Of 3,000 pairs, 290 prefer a refusal over an answer.
- **Quotas raised on 2026-12-27, approved by the owner.** v0.1 asks for 23% `no_call` and 16% `error_recovery` instead of 15% and 10%, because `sft-v1` needs 1,200 and 800 such rows. See the [M4 rehearsal](../../docs/results/m4/README.md).
- **Decide before the first v0.1 batch,** because each starts a new campaign if changed later: `proposal_batch_size` (16 tasks use only 48 of the 64 server slots) and the turn budget of 1,024 tokens. The pilot should settle both.
- **A person must do the audits:** 12 blocks of 20 rows and then 200 final rows. No model may do it.
- Raw parser examples (`tests/engine/fixtures/gemma_raw.jsonl`) are hand-written. Add at least 20 captured ones after the pilot.
- Fallback routing works in tests. Switching means stopping one server, starting the other and resuming. The engine says `needs_fallback_teacher` when it is time.
- 03E first. Complete when the pilot has 45 terminal outcomes, each domain gave at least one valid call, and every `malformed_reply` has been read. Raw turns are in the `attempts` table of `~/.cache/temper/engine/temper-pilot/ledger.sqlite`.

## Session history

Append one entry per session. Keep the summary above current and preserve earlier failures and decisions below. Use `N/A` with a reason for genuinely inapplicable fields.

| Date and owner | Revision | Steps attempted | Outcomes and evidence | Next action |
| --- | --- | --- | --- | --- |
| 2026-12-31, Claude Code | On top of `d8accdd`, see `git log` | 03B, 03F review fixes | A seed without a fair task no longer ends a campaign, and with it every resume. `HubStore` repeats requests after a transient error and recognises its own commit when only the reply was lost. Local revisions derive from content. `release` builds beside the target and renames, writes a candidate again, and never replaces a sealed version, another version or files that no build wrote. `data/imports-v2` was screened against `m1-6da401818bd9`. All 15,000 rows also pass against `m1-1d046190b4d4` (`uv run temper-engine validate --version imports-v2`, exit 0), so it stays. CPU suite: 1,657 passed, 17 skipped. Parity environment, `tests/train tests/export`: 645 passed. `ruff check .`, `ruff format --check .`, `uv lock --check`, `temper-cloud reconcile` and `tests/gpu_preferences.py` (`dpo` and `grpo`, in the training image, same losses as recorded) exited 0. No live jobs or spend. | Unchanged |
| 2026-12-27, Codex | Uncommitted on `ff28891` | 03F, 05D review fixes | Added required trajectory source to `packages/engine/src/temper_engine/derived.py` and propagated it through `temper_train/data/prompts.py`. Verified source and license in `tests/train/data/test_prompts.py`. Regenerate any earlier prompt shards. Live pilot skipped pending endpoint setup. CPU `uv run --no-sync pytest -n auto` exited 0 (1,580 passed, 14 skipped). `uv run --no-sync temper-cloud reconcile` exited 0. No live jobs or spend. | After setup, serve `configs/jobs/teacher.yaml` and run the 45-attempt pilot. |
| 2026-12-27, Cursor | Uncommitted review fixes | None. Review repairs | `judge()` now refuses bad provenance, a prohibited generator, a mismatched `traj_id`, and envelope identity drift. Listed campaign tasks must use train seeds. `restore` takes the writer lock. An excluded SFT pool fails with a clear error. `uv run pytest tests/engine tests/importers`: passed as part of 1556 CPU tests | Unchanged |
| 2026-12-27, Claude Code | During Plan 06 | None. Note only | vLLM turns text messages into lists for Gemma, and its template then adds a space after the system prompt that training never had. Both teacher jobs now pass `--chat-template-content-format string`. The owner chose MIT for the generated rows. No teacher has run | Unchanged |
| 2026-12-27, Claude Code | During Plan 04 | 03D | v0.1 quotas raised. xLAM imported, 15,000 public rows | Owner setup, pilot |
| 2026-12-27, Claude Code | See `git log` | 03A–03D, 03F tooling, rehearsal of 03E | 952 CPU tests and 55 parity tests pass. 12,000 public rows selected. No teacher, no spend | Owner setup, pilot, freeze the M1 suite, then v0.1 |

## Prompt for a fresh session

**If unfinished**

> Read `plan/03-data-engine-and-dataset.md` and `plan/handoffs/03-data-engine-and-dataset.md`. Verify the last checkpoint and continue the first unfinished step of Plan 03. Update the handoff with measured results, open issues and the next exact action before stopping.

**For Plan 04 after the required checks pass**

> Read `plan/handoffs/03-data-engine-and-dataset.md` first, then `plan/04-training-math-and-sft.md` and its handoff. Verify the prerequisite evidence and implement Plan 04 only. Continue independent work if a prerequisite is blocked. Update the Plan 04 handoff before ending the session.
