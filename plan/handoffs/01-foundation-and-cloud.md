# Handoff 01 · Foundation and cloud

[Execution plan](../01-foundation-and-cloud.md) · [Next plan](../02-sandbox-and-evaluation.md)

**Status — BLOCKED on accounts and credentials. 01A–01D are complete with fakes and local runs. 01E and 01F need live providers.**

**Last updated 2026-12-31 (Asia/Kolkata), Claude Code**

**Next action — the owner completes "Owner setup" below. Then push both images (`infra/docker/build.sh train` and `serve`, then `docker push`), record their digests in `configs/images.json` and run `temper-cloud doctor` on both providers.**

This is the working record for this plan. Replace pending fields with observations as work proceeds. Use `IN PROGRESS`, `BLOCKED` or `COMPLETE` for execution status. Record scientific targets separately as met, missed or unmeasured. An unsuccessful experiment can still have a complete reproducible record. A dash means no evidence recorded.

## Checkout and input identity

- Branch `main`. Since 2026-12-27 it is pushed to the public repository [shreyasnarahari/temper-finetuning](https://github.com/shreyasnarahari/temper-finetuning). Implementation is in the commits listed by `git log`. The session ended with a clean tree.
- The checkout held only `plan/` and `project-plan/`. Two source assumptions were wrong: RunPod REST v1 is retired, and the pinned `typer` and `huggingface-hub` cannot be installed with the training stack.
- `uv sync --locked`, Python 3.12.16, `uv.lock` SHA-256 `96639e2cbfe4b053597032ba4ea86c05c97bc9fe0c7a81fc9226526479986164`. On this machine set `UV_PROJECT_ENVIRONMENT=$HOME/.cache/temper/venv-cpu` first. The images use Python 3.12.3. No registry digest exists yet.
- Five packages, `infra/docker/`, `configs/`, `tests/`, CI. Decisions: [0001](../../docs/adr/0001-dependency-groups.md), [0002](../../docs/adr/0002-runpod-rest-v2.md), [0003](../../docs/adr/0003-launch-plans-and-checkpoints.md).

## Verify inherited inputs

Check each dependency before using it. Record the revision you actually loaded, how you checked it and which steps a mismatch affects. Continue work that has no dependency on a missing input.

| Source | Input to verify | Actual identity and check |
| --- | --- | --- |
| [Source design](../../project-plan/Temper%20execution%20plan.md) | Workspace inventory, source assumptions, available tooling and unknown credentials by name only | Read in full. All 25 pins exist on PyPI. RunPod and Modal prices match the source table. uv, Docker (no buildx) and `gh` are installed. A Modal profile exists and is accepted. `HF_TOKEN`, `WANDB_API_KEY`, `RUNPOD_API_KEY` and `VLLM_API_KEY` are not set. The `gh` token cannot push packages |

## Progress and evidence

For every row give the latest result, exact command or test selector, exit status and a durable log or artifact reference. Distinguish fake, local and live checks. For a skipped check record the reason.

| Work item | Result | Command and exit status | Proof or failure detail |
| --- | --- | --- | --- |
| [01A](../01-foundation-and-cloud.md#01a-create-a-reproducible-cpu-checkout) · CPU workspace, deterministic CI and import boundaries | Complete. The first hosted run passed all 7 jobs at `53f4825` | `uv run pytest -n auto`, `uv run ruff check .`, exit 0 | [cpu.md](../../docs/results/m0/cpu.md). [Hosted run](https://github.com/shreyasnarahari/temper-finetuning/actions/runs/51996723619) |
| [01B](../01-foundation-and-cloud.md#01b-resolve-a-job-without-side-effects) · Job resolution, cost arithmetic and dry-run payloads | Complete | `uv run pytest tests/cloud/test_spec.py tests/cloud/test_resolve.py tests/cloud/test_ledger.py`, exit 0 | Every input variation in the table, the 85-minute deadline, and eight launches competing for three slots in threads and processes |
| [01C](../01-foundation-and-cloud.md#01c-exercise-each-provider-lifecycle) · Provider lifecycle and endpoint readiness | Complete against fakes. No live request to allocate anything | `uv run pytest tests/cloud/test_provider_contract.py tests/cloud/test_runpod.py tests/cloud/test_modal.py`, exit 0 | `tests/cloud/snapshots/`. Modal functions are built by the real SDK in separate interpreters |
| [01D](../01-foundation-and-cloud.md#01d-prove-durable-run-state) · Checkpoint recovery and concurrency faults | Complete on a local store and a fake Hub. No live Hub commit | `uv run pytest tests/train`, exit 0 in both environments | Also a real Hugging Face Trainer interrupted in mid-accumulation, in the parity environment |
| [01E](../01-foundation-and-cloud.md#01e-qualify-images-and-shutdown-behavior) · Image qualification and shutdown proof | Partial. Shutdown is proven with local processes. Both images build and pass on a local GTX 1650. Nothing is pushed, and no 48 GB card has been tried | `uv run pytest tests/cloud/test_entrypoint.py`, `temper-train probe` and `infra/docker/check_serving.py` in the images, all exit 0 | [images.json](../../docs/results/m0/images.json). GPU probing found missing gcc and `Python.h`, which Triton needs. Both are fixed |
| [01F](../01-foundation-and-cloud.md#01f-execute-the-recovery-experiment) · 50-step controls and cross-provider continuity | Not run. Rehearsed locally | `uv run pytest tests/cloud/test_resume_trace.py`, exit 0, live check skipped | [Local rehearsal](../../docs/results/m0/resume-local-rehearsal.json): 20 of 20 errors are 0.0 against both controls. This says nothing about RunPod or Modal |

## Artifacts for the next session

The third column contains proposed locations. Fill the last column with the actual paths or immutable remote revisions, checksums and measured values. Keep raw private data, secret values and signed URLs out of this document.

| Item | Record these details | Planned location | Actual evidence |
| --- | --- | --- | --- |
| CPU and CI | Python, uv, lock digest, sync command, suite URL, timings, skipped tests | `docs/results/m0/cpu.md` | Present |
| Images | Train and serve digests, platform, registry pull and probe results | `docs/results/m0/images.json` | Present for local builds of `8a17a50`, rebuilt during Plan 02 because the lock changed. Registry digests are null |
| Provider contract | Payload fixture paths, active defaults and dry-run command per provider | `tests/cloud/snapshots/` | Six files, batch and serve for each provider. `uv run temper-cloud run configs/jobs/smoke.yaml --provider runpod --dry-run` |
| Recovery | Control IDs, interrupted run ID, checkpoint revision, 20 errors and worst step | `docs/results/m0/resume.json` | Absent until 01F runs. Put the four live traces in `docs/results/m0/traces/` and the skipped test will check them |
| Persistent state | Private model and data repo IDs, branch convention, cache policy and secret names only | `configs/cloud.yaml` | Repository names are null. Branch `run/<run_id>`. Cache at `/cache/hf`. Secrets `HF_TOKEN`, `WANDB_API_KEY`, and `VLLM_API_KEY` for endpoints |
| Spending | Observed rates, billable seconds, monthly balance and remote terminal states | `docs/results/compute.csv` | Forecast only. Zero billed seconds |

## Restore and verify

Run `uv lock --check` and `uv run pytest tests/test_workspace.py tests/cloud` from the checkout. Confirm the smoke fixture can restore on CPU before invoking a provider. For an interrupted leg, verify the committed manifest and remote terminal state before submitting the same run ID. Never create a second live copy of the interrupted run.

- `uv run temper-cloud run configs/jobs/smoke.yaml --provider local` from the repository root ends with `"state": "done"`. `uv run temper-cloud reconcile` then exits 0.
- No remote state exists. The first new result will be a RunPod control run with 50 trace rows.
- No provider job was ever created. The only live call was a read-only credential and secret lookup on Modal. No outstanding charges.
- 0 GPU hours, $0 spent, $150 monthly cap untouched. 01F should take under 1 GPU hour. Its two RunPod legs reserve at most $1.09 each and its two Modal legs at most $2.44 each.

## Decision for the next session

Sandbox coding can proceed with working CPU imports and the local provider. Real model baselines depend on qualified serving images and endpoint readiness. Production training additionally depends on checkpoint recovery. Distinguish these three permissions to proceed in the disposition.

- **Sandbox coding may start.** CPU imports, the fake policy interface (`temper_sandbox.core.records.Policy`, `temper_engine.policy.FakePolicy`) and the local provider work.
- **Real model baselines may not start.** They need a pushed serving image and a live readiness check.
- **Production training may not start.** The cross-provider recovery target (error at most 1e-4) is unmeasured.
- Plan 02 sandbox work. `tests/test_fake_flow.py` and `tests/test_engine_stack.py` pass.
- 01E registry pulls and GPU probes, and all of 01F. `temper-cloud doctor --provider runpod` and `--provider modal` list exactly what is missing.
- Local GPU recovery on updates 31–50: CUDA resumed on CUDA differs by 0.0, CPU resumed on CUDA by at most 1.8e-07.
- Unverified assumptions to check on the first live run: the pod-scoped RunPod key may change `stopAt`; `restarts.lastExitCode` carries codes 75 to 79; Modal delivers its eviction signal to the main thread with enough time to save (25 s are assumed); a real checkpoint upload fits in 180 s (`UPLOAD_SECONDS`).
- RunPod v2 instead of v1. Training uses huggingface-hub 1.33.0, everything uses typer 0.28.0. Adapters take a `SubmissionPlan`. The pod ends by exiting with `stopAt` as a backstop, not by stopping itself.
- Modal costs $2.44 an hour with CPU and memory, not $1.99, so expect Modal work to cost about 22% more than the source forecast.
- Not implemented: storage and transfer cost tracking, W&B heartbeats (heartbeats go to `events.jsonl`), the daily schedule for `reconcile`, and RunPod CPU prices for the M7 merge (a launch fails until one is added).
- 01E. Open `configs/images.json`. It is complete when `temper-cloud doctor` passes on both providers and `docs/results/m0/images.json` holds a GPU probe from each.

## Owner setup

These steps need the owner's accounts. Names must match exactly.

1. **Hugging Face.** Create the private repositories `<namespace>/temper-ckpt` (model) and `<namespace>/temper-data` (dataset), each with an initial commit. Put their names under `hub` in `configs/cloud.yaml`. Create a token that can write to both.
2. **Image registry.** Run `gh auth refresh -s write:packages`, then log Docker in to `ghcr.io`. Create a separate read-only token for the providers to pull with.
3. **RunPod.** Create an API key and export it as `RUNPOD_API_KEY`. Add secrets `HF_TOKEN`, `WANDB_API_KEY` and `VLLM_API_KEY`. Add the registry credential and put its ID in `runpod.registry_id`.
4. **Modal.** Create the secret `temper` with the same three keys, and `temper-registry` with `REGISTRY_USERNAME` and `REGISTRY_PASSWORD`.
5. **GitHub.** Done on 2026-12-27. The repository is public, with secret scanning and push protection on. Never commit a key, and keep the Hugging Face repositories of step 1 private.
6. **xLAM terms.** Done on 2026-12-27. The terms are accepted and this machine is logged in to Hugging Face. The launcher still needs `HF_TOKEN` in its environment and in the provider secrets.

## Session history

Append one entry per session. Keep the summary above current and preserve earlier failures and decisions below. Use `N/A` with a reason for genuinely inapplicable fields.

| Date and owner | Revision | Steps attempted | Outcomes and evidence | Next action |
| --- | --- | --- | --- | --- |
| 2026-12-31, Claude Code | On top of `d8accdd`, see `git log` | 01B, 01C, 01E review fixes | Fixes of a review of the whole repository. **Money:** a pod that may exist is recorded as `unknown` with its reservation, never as failed at $0. After a lost reply the retry goes on at the same GPU type. `reconcile` leaves a launch in progress alone (RunPod 25 minutes, Modal 70) and goes on after an attempt that it cannot check. A retried Modal job is charged for every container, and a result that Modal has dropped settles by the clock. A Modal endpoint whose entrypoint dies while starting stops its app. **Records:** they need a private repository, reads are repeated, and a private key is masked over several lines. A cut metrics reply no longer ends a server. A launch says when a cost limit cuts it short: 26 job files on Modal, none on RunPod. See `tests/cloud`. CPU suite: 1,657 passed, 17 skipped. Parity environment, `tests/train tests/export`: 645 passed. `ruff check .`, `ruff format --check .`, `uv lock --check`, `temper-cloud reconcile` and `tests/gpu_preferences.py` (`dpo` and `grpo`, in the training image, same losses as recorded) exited 0. No live jobs or spend. | Unchanged. New on the first live Modal endpoint: check that a container may stop its own app (`stop_app` in `modal_app.py`) |
| 2026-12-27, Codex | Uncommitted on `ff28891` | 01C, 01E review fixes | Allowlisted the installer in `.dockerignore`. A network-disabled `docker build --file - --network none .` from scratch ran the shared COPY successfully (exit 0, local image `cb87606fd525`). Buildx was unavailable (125). Full images skipped because `build.sh` requires committed inputs. `tests/cloud/test_cli.py` covers the unknown and confirmed-stopped cases. A confirmed stop with zero tasks settles the full Modal reservation. The sandbox blocked socket creation in the first focused run. The same 55 tests passed outside it. CPU `uv run --no-sync pytest -n auto` exited 0 (1,580 passed, 14 skipped). 13 skips need parity and one needs live recovery traces. `ruff check .` and `ruff format --check .` exited 0. `uv run --no-sync temper-cloud reconcile` exited 0. No live jobs or spend. | After owner setup and a clean commit, run `infra/docker/build.sh train` and `infra/docker/build.sh serve`. |
| 2026-12-27, Cursor | Uncommitted review fixes | None. Review repairs | Doctor now requires `VLLM_API_KEY`. `temper-cloud run` redacts watch output and ledger detail. Launch errors are stored redacted. Modal reconcile leaves a handle-less attempt `unknown` with the reservation held. Hub attempt records refuse a second write. `run.json` records `seed` and `data_hash`. `uv run pytest -n auto`: 1556 passed, 14 skipped, 6 failed on the WSL `COde`/`Code` path case. `temper-cloud reconcile` exit 0 | Unchanged |
| 2026-12-27, Claude Code | During Plan 06 | None. Note only | Both images need a rebuild. The training image now installs the `export` group and llama.cpp's converter, the serving image also has a CUDA `llama-server`. Jobs can ask for `disk_gb`. The idle check reads llama-server's metrics too. The 31B merge runs only on Modal until RunPod has a CPU price | Unchanged |
| 2026-12-27, Claude Code | During Plan 04 | None. Note only | `uv.lock` is now `a64bdff4…`, workspace metadata only. The serving image stays valid. The training image needs a rebuild for the new code. `container_disk_gb` raised from 60 to 120, because the 31B is a 62.5 GB download | Unchanged |
| 2026-12-27, Claude Code | During Plan 03 | None. Note only | `uv.lock` is now `00bb3c1c…`, workspace metadata only. The `8a17a50` serving image is still right for the teacher. Rebuild the training image before M4 | Unchanged |
| 2026-12-26, Claude Code | Same day, during Plan 02 | Image rebuild | `uv.lock` is now `c4132775…`. Both images rebuilt from `8a17a50` and pass on the local GPU | Unchanged |
| 2026-12-26, Claude Code | See `git log` | 01A–01D, 01E in part, 01F rehearsal | 308 CPU tests and 55 parity tests pass. Both images pass on a local GPU. No provider job, no spend | Owner setup, then push the images |

## Prompt for a fresh session

**If unfinished**

> Read `plan/01-foundation-and-cloud.md` and `plan/handoffs/01-foundation-and-cloud.md`. Verify the last checkpoint and continue the first unfinished step of Plan 01. Update the handoff with measured results, open issues and the next exact action before stopping.

**For Plan 02 after the required checks pass**

> Read `plan/handoffs/01-foundation-and-cloud.md` first, then `plan/02-sandbox-and-evaluation.md` and its handoff. Verify the prerequisite evidence and implement Plan 02 only. Continue independent work if a prerequisite is blocked. Update the Plan 02 handoff before ending the session.
