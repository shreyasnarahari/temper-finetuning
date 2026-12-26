# 01 · Build the workspace and prove cloud recovery

**M0 · Week 1 · About 1 GPU hour for the smoke test.** Start here. The first deliverable is a small LoRA job that can move between providers without changing its next update.

[Source plan](../project-plan/Temper%20execution%20plan.md) · [Pipeline diagram](../project-plan/images/chart-e35fef59cff7f769.png) · [Next — sandbox and evaluation](02-sandbox-and-evaluation.md)

## Starting or resuming this plan

Start with the [source design](../project-plan/Temper%20execution%20plan.md) and inventory the checkout. Open the [Plan 01 handoff](handoffs/01-foundation-and-cloud.md) before editing. If work has started, verify its last successful check and continue from the first unfinished step. Use the step IDs 01A–01F below to record progress. Treat all proposed filenames, CLI options and example values as implementation targets until verified.

**Session deliverable.** Update the linked handoff in place after every work session, including partial execution or a blocked run. Record the code revision or uncommitted changes, actual tests, evidence paths, live resources and exact next action. A chat summary alone cannot carry this state into a fresh session.

**Execution order**

Use the numbered sections as design references while working through these six steps. Record a checkpoint after each step and before stopping a paid job.

| Step | Work | Reference sections |
| --- | --- | --- |
| [01A](#01a-create-a-reproducible-cpu-checkout) | CPU workspace, deterministic CI and import boundaries | 1.1 |
| [01B](#01b-resolve-a-job-without-side-effects) | Job resolution, cost arithmetic and dry-run payloads | 1.2–1.3 |
| [01C](#01c-exercise-each-provider-lifecycle) | Provider lifecycle and endpoint readiness | 1.2 |
| [01D](#01d-prove-durable-run-state) | Checkpoint recovery and concurrency faults | 1.4 |
| [01E](#01e-qualify-images-and-shutdown-behavior) | Image qualification and shutdown proof | 1.1, 1.3 |
| [01F](#01f-execute-the-recovery-experiment) | 50-step controls and cross-provider continuity | 1.4 |

## How to use the six plans

The repository starts with the design and diagram. All paths, commands, fixtures and reports below describe work to implement. Check boxes only after saving the corresponding evidence. Use repository-relative paths throughout. The source supplies model choices, targets, initial pins and estimates. The plans propose implementation details where the source leaves choices open. Record changes in `docs/adr/` with the motivating test, alternatives, decision and affected runs.

| Order | Weeks at roughly 10 hours/week | Work | Evidence needed by the next stage |
| --- | --- | --- | --- |
| 01 | 1 | M0 · workspace and cloud | Locked images, CPU CI, recovery comparison |
| [02](02-sandbox-and-evaluation.md) | 1–3 | M1 · sandbox and evaluation | Golden tests, immutable tasks, three base scorecards |
| [03](03-data-engine-and-dataset.md) | 3–5 | M2 · LangGraph and imports | Audited `temper-data` tag `v0.1` |
| [04](04-training-math-and-sft.md) | 5–8 | M3 · loss parity, M4 · SFT | Reference tests, three SFT adapters, ablations |
| [05](05-dpo-and-grpo.md) | 8–11 | M5 · DPO, M6 · GRPO | Two independent comparisons against the corresponding SFT parents |
| [06](06-export-and-release.md) | 11–12 | M7 · merge, quantize and publish | Reproducible artifacts, measured quality deltas, cards and report |

M3 arithmetic and CPU fixtures can run alongside M2. Schedule GPU work serially on one 48 GB device. Gemma 4 31B ends at SFT. Ministral 3 14B continues to DPO. Gemma 4 E4B continues from its own SFT to GRPO. The project needs no external agent projects. Deterministic code grades every Temper episode and reward. Human audits check that code. No model judges, Qwen models or Qwen-generated training data, paid API teacher, full fine-tuning or multi-GPU runs.

## 1.1 Establish the workspace before renting hardware

- [x] Create the root `pyproject.toml`, `uv.lock`, Python 3.12 pin, `AGENTS.md`, `.gitignore`, `tests/`, `configs/{jobs,train}/`, `infra/docker/`, `docs/{adr,results}/` and `.github/workflows/cpu.yml`. Ignore raw data, credentials, caches, SQLite files, checkpoints and build outputs. Ensure the implementation has a Git commit to identify images before building them.
- [x] Use five installable workspace members as below. The source tree also lists `packages/export/`. Start that directory as scripts using the training environment with a separate export dependency group. Revisit packaging only if conversion dependencies conflict.
- [x] Put determinism, provenance, provider isolation, model exclusions and evaluation split rules in `AGENTS.md`. Include the session convention there. Read the matching plan and incoming handoff at startup, then update the matching file under `plan/handoffs/` with evidence before ending a session. Add a test that scans imports and provider REST hostnames outside cloud code. Reject provider-specific fields in job YAML. Test one intentionally failing fixture for each check.
- [x] Separate default CPU, training, serving, evaluation and export requirements. CPU CI must import CLI help and execute fake-model flows without CUDA, remote credentials or model downloads. Keep resource-heavy tests explicitly marked. Make a CPU PyTorch group available for M3.

| Member under `packages/` | Import | First executable test |
| --- | --- | --- |
| `sandbox` | `temper_sandbox` | Seed and serialize an empty backend twice |
| `engine` | `temper_engine` | Fake policy returns one canonical assistant turn |
| `train` | `temper_train` | Save and recover a tiny model locally |
| `evalkit` | `temper_eval` | Score two known Boolean vectors |
| `cloud` | `temper_cloud` | Local subprocess returns exit code, handle and logs |

### Lock and image qualification

- [x] Transcribe the source's pinned versions table in full into the appropriate groups. Start with torch 2.14.0, Transformers 5.18.0, Unsloth 2026.12.8, zoo 2026.12.6, TRL 1.19.0, PEFT 0.22.0, datasets 4.8.5 and vLLM 0.36.0. Check LangGraph 1.3.3 and SQLite checkpoint 3.2.0 together. Use W&B for the planned logging tables. Treat every version as a candidate until resolved and imported on the target platform.
- [ ] Resolve and freeze the dependency graph. If a wheel or combination is unavailable, capture the solver error, isolate the smallest conflicting group and test a compatible substitution in a clean environment. Record the actual pins and rerun compatibility probes. Never upgrade automatically during a run.
- [ ] Build `train.Dockerfile` and `serve.Dockerfile` from CUDA bases compatible with the resolved torch wheel. Install from the lock, include the workspace code and cloud entrypoint, and assert the selected groups import. Test a tensor operation, adapter save/load and a small generation on the target GPU. Capture CUDA, driver, package inventory and peak memory.
- [ ] Push qualified images to a private registry tagged by Git SHA. Save digests and lock hash in `configs/cloud.yaml` or an immutable referenced manifest. Resolve image names to digests at submission. Confirm both providers can pull them.

## 1.2 Specify one job and three providers

Implement `packages/cloud/src/temper_cloud/spec.py` first. Follow the source `JobSpec`, `Endpoint` and `Provider` signatures. Reject unknown keys, empty commands, nonpositive limits, serve without a port, batch with a public port and FP8 with `48gb-any`. Accept environment values for nonsecrets and names for secrets. Pass command arguments as an array. Make a CPU allocation extension for the M7 high-memory merge, with explicit RAM, zero GPUs and a separate price.

`configs/jobs/smoke.yaml` should target a fixed, locally generated training fixture.

```yaml
name: smoke-lora
kind: batch
image: train
command: ["temper-train", "smoke", "--steps", "50", "--resume"]
gpu: 48gb-ada
max_hours: 1
max_cost_usd: 5
secrets: ["HF_TOKEN", "WANDB_API_KEY"]
cache_dir: /cache
```

- [ ] Create private `temper-ckpt` model and `temper-data` dataset repositories for the intended namespace. Configure matching secret names on both providers, registry access and an authenticated inference endpoint. Keep provider credentials in cloud code and redact headers, command logs and exceptions. Test the redactor with sentinel values.
- [x] Add `cli.py` commands `doctor`, `run`, `serve`, `logs`, `stop` and `cost`. Resolve explicit provider flag before config default. Add `--dry-run` for sanitized payloads, `--run-id` for stable recovery and an attempt ID for each launch. Persist the handle immediately. Disambiguate repeated names by run ID.
- [x] Implement `providers/base.py` with submit, serve, status, logs and idempotent stop. Normalize states to queued, running, done, failed or stopped. On a submission timeout reconcile by attempt ID before creating another resource.

| Adapter | Translate | Failure test |
| --- | --- | --- |
| `local.py` | Subprocess with isolated cache, captured logs, fake clock, forwarded signals | Kill the child, preserve exit code, stop twice |
| `runpod.py` | REST v1 pods, image auth, start command, volume, secrets, `8000/http` for serve, stop and terminate operations | Simulate capacity errors, delayed proxy, missing handle and failed stop |
| `modal_app.py` and `modal.py` | Read sanitized `TEMPER_JOB_SPEC` before decorators, registry image, volume, named secret, batch function or web server, timeout in seconds | Simulate repeated invocation and preemption with the same run ID |

Use L40S first on both. RunPod may try RTX 6000 Ada then L40 for `48gb-ada`. Allow A6000 or A40 for `48gb-any` only when the workload supports them. Return `TEMPER_LLM_BASE_URL` ending in `/v1` and `TEMPER_LLM_MODEL` only after a bounded readiness poll of `/v1/models` finds the requested model. Tear down a failed deployment. Ensure probes do not reset the 15-minute request idle timer.

## 1.3 Bound cost and make execution observable

- [ ] Seed `prices.py` from the dated source estimates and refresh rates before booking. Track GPU seconds, CPU time, storage and transfer separately. Use the lower applicable job ceiling from the spec and config. The source proposes a $15 job default, $25 config ceiling and $150 monthly cap. Reserve expected spend against the remaining monthly cap before allocating. Fail closed on unknown rates.
- [ ] In `entrypoint.py` set `HF_HOME=/cache/hf`, check hardware and image versions, start the child and heartbeat, then watch runtime, spend and idle time. Compute a stop deadline from the earliest limit minus measured checkpoint upload time and shutdown margin. Keep each segment below six hours. Retain the full training schedule across segments.
- [ ] On termination signal request a save at an optimizer boundary. Bound the wait, preserve the last complete checkpoint and return a retryable status for preemption. Distinguish budget exhaustion from preemption so retries cannot reset spend. Push logs and `run.json` in cleanup. Stop the RunPod pod using its own ID even if upload fails. Verify provider state externally and reconcile stale Temper-owned jobs daily.
- [ ] Write one immutable attempt record per segment. Include run ID, parent, code SHA, image digest, lock and config hashes, model and tokenizer revisions, data tag and hash, sandbox version when applicable, seed, provider, handle, GPU, timestamps, steps, rate, estimated charge and exit reason. Exclude provider and attempt metadata from the training compatibility hash.

The source estimates 40–50 GPU hours, roughly $45–55 on RunPod or $80–100 on Modal before storage. The individual phase ranges sum to **41–50 hours** including 5–6 shared evaluation hours and 3–4 recovery hours. Track both separately. After each session replace estimates with measured throughput and remaining work. Prioritize core runs over stretch experiments.

### Check the workload against the budget

Use this ledger as the starting forecast. Add columns for actual billed seconds, remaining units, observed units per hour and projected cost in `docs/results/compute.csv`. Count a resumed segment once per billed attempt. Keep CPU merge and persistent storage separate from GPU hours.

| Work | Planned GPU hours | Measurement to take before scaling |
| --- | ---: | --- |
| M0 recovery | 1 | Seconds to start, save, restore and stop on each provider |
| M2 generation | 3–4 | Accepted verified rows per billed hour after all filters |
| M3 parity runs | 1 | Two curves over the same 1,000 rows including setup |
| M4 main runs | 11–13 | Seconds per optimizer update at real lengths for 375, 500 and 1,000 updates |
| M4 ablations | 1–2 | Seconds per update for each 250-update variant |
| M5 collection and training | 4–5 | Time for four episodes per task plus time per retained pair |
| M6 curriculum and GRPO | 10–12 | Eight-sample screening time plus seconds per 64-completion update |
| M7 builds | 2 | Conversion and reload time by model and format |
| All scored evaluations | 5–6 | Completed episodes per second, external benchmark time and model load overhead |
| Recovery reserve | 3–4 | Consume only against named failures or measured overruns |

Before M2, time a representative mix of short, long and parallel pilot tasks with the intended serving concurrency. Eight main stage rows × 400 tasks × four attempts (one greedy and three sampled) yield 12,800 episodes. The 14 export builds add 5,600 greedy episodes if all are scored afresh. Finishing those 18,400 in six hours requires about **0.85 completed episodes per second** on one GPU, before dev checks, external benchmarks and model loads. Benchmark both vLLM and llama-server as soon as representative builds exist.

Recompute the forecast as the sum of remaining episodes divided by the measured rate for each runtime, plus measured overhead. Reuse a score only if weights, runtime, prompt, task, decode settings and scorer digests all match. If the forecast exceeds the allowance, record the gap, defer optional work and protect all required comparisons. Leave incomplete cells visible if a hard spending cap prevents completion.

## 1.4 Implement portable checkpoints and prove continuity

- [x] Build `temper_train/hub_ckpt.py` with `HubCheckpointCallback` and `find_latest(run_id)`. Store adapter, optimizer, scheduler, scaler if active, trainer state, all RNG states, sampler position, consumed row count and stage-specific state. Save early at step 50, every 200 updates thereafter, every 100 for GRPO, at explicit milestones and at orderly shutdown.
- [x] Write to a unique step directory on branch `run/<run_id>`. Publish a checksummed completion manifest last. Verify download before pruning. Retain two latest complete recovery points and pin selected evaluation artifacts separately. Reject concurrent writers using a branch revision check.
- [x] On `--resume` validate training identity, ignore partial uploads, restore sampler and randomness before fetching the next batch and pass the checkpoint to the trainer. Fail clearly if a known run has no valid recovery point. Test partial upload, corrupt latest, incompatible data and repeated resume.
- [ ] Implement a 50-update deterministic LoRA fixture with explicit step-30 save. Run uninterrupted controls, then interrupt a distinct run after the committed step 30 on RunPod. Start the same run ID on Modal with identical training config. Compare row IDs, LR and losses for every step 31–50. Save maximum absolute loss error and first divergence. Check dropout, sampler skip, device and kernel settings first if it exceeds `1e-4`.

## 1.5 Implementation sequence and test cases

Use the IDs below as restart points. Each one has a local proof that can run without launching another cloud job. Keep external observations in separate evidence files so a mock response cannot qualify a provider.

### 01A. Create a reproducible CPU checkout

- [x] Start with `tests/test_workspace.py`. Install each member from its own `pyproject.toml` and import it in a clean subprocess from a temporary working directory. Assert imports resolve inside the checkout. Remove accidental dependence on running from a package's source folder.
- [x] Add entry points `temper-cloud`, `temper-engine`, `temper-train` and `temper-eval`. Require `--help` to succeed with empty provider and Hub configuration. In M0, help for future commands may describe planned work. Never emit a success result for an unimplemented command.
- [x] Declare allowed dependencies. Sandbox imports none of the other members. Engine can import sandbox. Training and evaluation can use sandbox and shared engine parsers. Cloud invokes workloads as subprocesses. Keep trainer imports inside the command that needs them.
- [ ] Make CPU CI restore the lock, run lint, formatting and tests, and upload test timings on failure. Add a test that disables outbound network calls during the fake suite. Record the interpreter version, lock digest, exact sync command and count of skipped tests with reasons in `docs/results/m0/cpu.md`.

### 01B. Resolve a job without side effects

Implement `resolve_job(path, provider_override, run_id)` as a pure configuration step and `plan_submission(resolved, rate, budget)` as a second step. Never read a provider credential while generating a dry-run snapshot. Build one fixture for each combination of batch or serve and local, RunPod or Modal.

| Input variation | Expected behavior |
| --- | --- |
| Job omits GPU and cost | Materialize defaults before hashing the effective settings |
| Same settings with reordered YAML | Identical training identity and serialized payload except explicitly varying attempt fields |
| Changed provider or volume name | Same training identity, new execution metadata |
| Changed LR, tokenizer, ordered data IDs or effective batch | Reject resume with a field-level diff |
| Secret value in `env` or unknown job key | Validation error before submission, redact the value |
| Missing rate, numeric limit of zero or exhausted monthly balance | Refuse the launch and explain the limiting value |
| Name contains spaces in an argument | Preserve a single argv item from YAML through subprocess execution |

Use integer currency subunits or decimal arithmetic. With a fixture rate of $2/hour, a $3 job balance, two hours requested and a five-minute shutdown reserve, the last safe work deadline is 85 minutes after billing starts. Simulate the clock crossing it and assert one checkpoint request. Concurrent reservations against the same remaining balance must serialize.

### 01C. Exercise each provider lifecycle

- [x] Write `tests/cloud/test_provider_contract.py` against a fake transport. Replay queued → running → done, queued → failed, interrupted → stopped and repeated stop after an already terminal result. Keep provider detail alongside normalized state. A missing handle on first lookup requires reconciliation before retry.
- [x] For serving, script three readiness replies in sequence. Return connection refused, then a model list missing the requested ID, then a matching ID. Only the third may produce an endpoint. Simulate a permanently wrong model and verify teardown and a bounded failure.
- [x] For Modal load two different specs in separate interpreter processes. Assert the second GPU, timeout and volume reflect its own spec. For RunPod capture the exact sanitized request path, image, volume mount, exposed ports and stop request. Save snapshots under `tests/cloud/snapshots/`.
- [x] Test an accepted request whose response is lost. Force reconciliation to return an existing handle. Assert exactly one allocation and attach subsequent log and stop calls to that handle.

### 01D. Prove durable run state

Use this proposed layout inside the private model repository. Scope each path to the run branch. Use a different attempt directory after preemption.

```text
attempts/<attempt-id>/run.json
attempts/<attempt-id>/events.jsonl
checkpoints/step-000030/adapter/
checkpoints/step-000030/trainer_state.json
checkpoints/step-000030/training_state/
checkpoints/step-000030/manifest.json
selected/<milestone>/manifest.json
```

The completion manifest must enumerate relative paths, byte lengths and SHA-256 digests. Include global update, next input offset, epoch, training identity, parent checkpoint revision and RNG state locations. Pin selected artifacts to a durable revision independent of rolling retention. Avoid retaining a pointer to a deleted recovery directory.

- [x] Simulate a network break after uploading weights but before committing the manifest. Restore the prior complete step. Corrupt one optimizer file after upload and prove its size or digest check fails. If no compatible checkpoint exists for an interrupted run, exit before a training update.
- [x] Save two distinct attempts at the same global step. Identical content can be acknowledged idempotently. Conflicting content must produce a diagnostic with both attempt IDs. Stop a stale writer from advancing the branch head.
- [x] On a fresh CPU process verify that the next five example IDs and next generated random tensor match the uninterrupted reference. Inspect the optimizer step counter and scheduler position, including interrupted accumulation. Replay any uncommitted microbatches from the preceding optimizer boundary.

### 01E. Qualify images and shutdown behavior

Create `tests/cloud/test_entrypoint.py` with a fake child that can terminate cleanly, hang, exit nonzero or ignore its first signal. Assert the sequence of start, heartbeat, save request, upload result and stop. Give each event UTC time and monotonic elapsed seconds. Use a finite grace period and preserve the original child exit reason even if cleanup also fails.

Record the build SHA, image digest, lock hash, CUDA runtime, GPU, package imports and inference probe under `docs/results/m0/images.json`. Validate both private registry pulls. On a cache miss and then a cache hit, compare the downloaded model revision and elapsed time. Verify a failed pull leaves no running resources. Record the actual provider-side status after each teardown.

### 01F. Execute the recovery experiment

Use `configs/jobs/smoke.yaml` with a deterministic synthetic tensor dataset, a tiny frozen linear base, trainable rank-two adapter, fixed initialization and no dropout. Save the fixture digest. Add `--stop-after-checkpoint 30` as a launcher control that leaves the 50-step target and scheduler intact. Implement the comparison in `tests/cloud/test_resume_trace.py` with a reusable file comparison helper.

| Trial | Starting state | Expected evidence |
| --- | --- | --- |
| Local control | Empty temporary store | 50 rows of trace data and a restorable checkpoint |
| RunPod control | Fresh run ID | Updates 1–50 with exact input IDs, LR and unrounded losses |
| Modal control | Different fresh ID, same initialization | Updates 1–50 and an environment diff against the first control |
| Interrupted leg | New ID on RunPod | Updates 1–30, complete remote manifest and confirmed stop |
| Recovery leg | Same interrupted ID on Modal | Updates 31–50 only, first input matching control update 31 |

Join each trace by global update and assert no missing or repeated keys. Compare all 20 resumed losses with both controls at absolute tolerance `1e-4`. Store each absolute error, worst step, first discrepancy, checkpoint revision and billable seconds in `docs/results/m0/resume.json`. If the two controls already diverge, isolate environment drift before diagnosing the restore code.

### Proposed verification commands

```bash
uv lock --check
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv run temper-cloud run configs/jobs/smoke.yaml --provider local
uv run temper-cloud doctor --provider runpod
uv run temper-cloud doctor --provider modal
uv run temper-cloud run configs/jobs/smoke.yaml --provider runpod --dry-run
uv run temper-cloud run configs/jobs/smoke.yaml --provider modal --dry-run
```

### M0 exit record

- [ ] Archive green CPU CI, sanitized payload snapshots, image probes and the 20-step comparison in `docs/results/m0/`. Check maximum error ≤ 0.0001 and zero skipped or duplicated updates.
- [ ] Reconcile every remote handle and cost. Demonstrate clean shutdown on success, failure, timeout and preemption. Hand the working fake policy interface and frozen environment to [Plan 02](02-sandbox-and-evaluation.md).

## Close the session

- [ ] Reconcile the six step IDs with the evidence in the [Plan 01 handoff](handoffs/01-foundation-and-cloud.md). Write measured outcomes separately from targets. Document failures, skipped checks and changed paths.
- [ ] Sandbox coding can proceed with working CPU imports and the local provider. Real model baselines depend on qualified serving images and endpoint readiness. Production training additionally depends on checkpoint recovery. Distinguish these three permissions to proceed in the disposition.
- [ ] Save the handoff with the implementation changes. Verify that its reproduction commands and evidence references work from the repository root. End with a link to that document and the next unfinished action.
