# 03 · Generate, audit and version the training data

**M2 · Weeks 3–5 · Estimated 3–4 teacher GPU hours.** Run the graph and SQLite on a local CPU. Rent a GPU only for teacher inference. The deliverable is a recoverable generation process and an immutable private dataset with at least 6,000 verified Temper trajectories.

[Source plan](../project-plan/Temper%20execution%20plan.md) · [Previous — sandbox](02-sandbox-and-evaluation.md) · [Next — math and SFT](04-training-math-and-sft.md)

## Starting or resuming this plan

Read the [incoming handoff](handoffs/02-sandbox-and-evaluation.md) and check the inputs you will use against the recorded revisions. Open the [Plan 03 handoff](handoffs/03-data-engine-and-dataset.md) before editing. If work has started, verify its last successful check and continue from the first unfinished step. Use the step IDs 03A–03F below to record progress. Treat all proposed filenames, CLI options and example values as implementation targets until verified.

**Session deliverable.** Update the linked handoff in place after every work session, including partial execution or a blocked run. Record the code revision or uncommitted changes, actual tests, evidence paths, live resources and exact next action. A chat summary alone cannot carry this state into a fresh session.

**Execution order**

Use the numbered sections as design references while working through these six steps. Record a checkpoint after each step and before stopping a paid job.

| Step | Work | Reference sections |
| --- | --- | --- |
| [03A](#03a-pin-one-campaign-before-starting-a-server) | Campaign configuration and frozen inputs | 3.1 |
| [03B](#03b-construct-the-smallest-reproducible-graph) | Six-attempt graph and duplicate audit replay | 3.2 |
| [03C](#03c-validate-local-persistence-at-every-crash-boundary) | Fault injection and cold restore | 3.3 |
| [03D](#03d-test-selection-math-imports-and-provenance) | Quotas, contamination and source accounting | 3.4–3.5 |
| [03E](#03e-execute-a-measured-pilot-and-the-real-audit) | Teacher pilot, generation and independent audit | 3.6 |
| [03F](#03f-seal-a-dataset-another-session-can-load) | Private dataset freeze and clean download | 3.6 |

**Entry check.** Require the M1 sandbox hash, frozen evaluation IDs and instruction index, golden policies, canonical records, working parser fixtures and M0 cloud and Hub access. Start importer fixtures and the When2Call sample early so M3 can overlap this milestone. Keep all generated and imported training examples out of the frozen evaluation ranges.

## 3.1 Make one teacher turn reliable

- [ ] Create `configs/jobs/teacher.yaml` for Gemma 4 26B A4B. Pin model and tokenizer revisions, use the serve image, `48gb-ada`, port 8000, `--quantization fp8`, `--max-model-len 16384`, `--gpu-memory-utilization 0.92`, `--max-num-seqs 64` and prefix caching. Check these options against the built image. Keep `gemma-4-thinking` with thinking disabled. Test the model's actual tool output before scaling.
- [ ] In `packages/engine/src/temper_engine/llm.py` read `TEMPER_LLM_BASE_URL` and `TEMPER_LLM_MODEL`. Add authenticated OpenAI-compatible requests, connection pooling and a shared semaphore capped at 64. Stable-sort declarations at the beginning of the common prefix. Log time in queue, time to first token, input and output tokens, finish reason and request ID.
- [ ] Budget the rendered prompt plus reserved completion against model context before sending. Reject an overflowing example with a reason. Truncating the start can remove the tool contract. Scope transient retries to a single rollout deadline. Bound backoff on throttling, timeouts and server errors. Stop the batch on persistent authentication or model mismatch.
- [ ] Extend `parsers/gemma.py` for `<|tool_call>call:NAME{...}<tool_call|>` and `<|tool_response>response:NAME{...}<tool_response|>` with `<|"|>` string delimiters. Scan nested values and delimiters inside quoted strings. Convert parsed calls into canonical arguments. Never accept generated tool results as backend evidence. Keep thinking separate.
- [ ] Capture at least 20 raw examples. Include final text, two calls, braces inside strings, nested arrays, Unicode, numbers, malformed closure, ambiguous names and a truncated response. Assert exact typed output or a specific error. Keep Mistral parsing independent and Hermes conversion inside imports.
- [ ] Test one real `ops` episode end to end, then replay the captured tool calls offline. Compare the final state and named checks with M1. Route refusal, invented-tool and malformed-answer examples through scoring. Keep transport failures separately retryable.

## 3.2 Build the graph in small, replayable batches

Use `graph.py` and one function per file under `nodes/`. Implement the source `EngineState` fields `batch_id`, `tasks`, `rollouts`, `kept` and `stats` with explicit reducers. Pass only `task`, `sample_index` and `temperature` to each `RolloutInput`. Assign a durable thread ID per generation campaign and a unique batch ID per deterministic proposal. Reset batch-local lists across iterations. Use the durable ledger for totals so replayed reducers cannot inflate counts.

| Node | Work to implement | Required fixture |
| --- | --- | --- |
| `propose_tasks` | Select training seeds from deficient quota cells, log proposal order and RNG state, skip completed keys | Same ledger and seed produce the same next proposal |
| `Send → rollout` | Fan out indices 0, 1, 2 at temperatures 0.3, 0.7, 1.0 with top_p 0.95 and top_k 64. Give each a fresh backend | Reorder completions and compare sorted IDs |
| `verify` | Rebuild the backend from seed, replay calls and recompute checks. Compare recorded results with trusted outputs | Tampering with a result quarantines the row |
| `critique` | Reject broken call links, repeated loops, ungrounded required IDs, missing responses, unfinished turns and leaked private fields by explicit rules | Keep a valid recovery sequence despite an earlier error |
| `dedupe` | Sort by stable priority and compare against committed and pending examples | Same survivors after shuffled fan-in |
| `quota_gate` | Reserve slots for eligible examples, record deferred examples and remaining deficits | Reject excess from a full template while keeping scarce categories |
| `audit` | At each 500 accepted candidates interrupt on a persisted sample of 20 | Resume the same sample after process loss |
| `persist` | Commit approved rows, rejects, audit decisions, quota counts and cursor atomically | Crash before and after commit with the same final counts |

- [ ] Verify the resolved LangGraph node timeout and error-handler interfaces with a deliberately slow fake policy. Apply 120 seconds per rollout including retries. If the installed interface differs, wrap the coroutine with a bounded timeout. Record failure class, attempt count and key. Let unaffected siblings finish.
- [ ] Add a conditional edge back to proposal until total and quota checks pass. Stop with a shortfall report if seeds are exhausted, the spend cap is reached or repeated batches make no progress. Include distinct rejection reasons and top deficient cells.
- [ ] Track teacher success per template as verified successes divided by scored attempts before dedupe. Investigate template bugs with golden replay. For rates below 30%, use the optional Gemma 4 31B FP8 teacher only on that batch. Set a minimum pilot sample size in config before routing, for example 30 scored attempts. Stop the first server before loading the second. Preserve model lineage.

## 3.3 Guarantee unique records across interruptions

- [ ] Implement `store.py` using local SQLite for the ledger and `SqliteSaver` for graph state. Keep both on local disk outside shared mounts. Use one writer and transactions. Suggested tables are `proposals`, `attempts`, `candidates`, `failures`, `accepted`, `audits` and `batch_commits`. Give `accepted.traj_id` a unique constraint and keep original payload hashes.
- [ ] Use M1 deterministic trajectory IDs. Persist returned generations before downstream filtering. On resume reuse saved outputs. A retry of a lost response may regenerate text. Keep one committed result per key and flag different payloads for inspection. Guarantee unique persisted rows even if the service receives a request twice.
- [ ] Treat checkpoint and ledger writes as separate failure points. Reconcile using batch commits on startup. Skip durable commits, rebuild pending candidates in deterministic order and derive quotas from accepted rows. Avoid side effects before `interrupt()` unless idempotent.
- [ ] Every ten minutes and at shutdown pause writes briefly, take consistent SQLite backups, record their shared watermark, verify integrity and upload a checksummed snapshot to private Hub storage. Restore into a clean local directory for a drill. A local disk loss can require replay since the last upload. Record the observed gap.
- [ ] Test forced shutdown mid-fan-out, after result storage, during an audit, after ledger commit and before the graph checkpoint. Resume with the same thread and `Command(resume=...)` where needed. Compare sorted IDs, checksums, quota counts, audit selections and failure counts against an uninterrupted fake run.

## 3.4 Filter without losing important behaviors

First reject split leakage, hash mismatch, failed verification and prohibited provenance. Then deduplicate and fill quotas on **kept Temper rows**. Store verifier-rejected attempts and failure traces separately with reason codes for analysis. They cannot replace on-policy M5 samples.

- [ ] Normalize instructions with a versioned Unicode, case and whitespace rule. Preserve meaningful entity IDs and numbers. Index word shingles with seeded datasketch MinHash, then calculate exact Jaccard for candidate pairs at the 0.85 threshold. Test short instructions separately. Compare a small exhaustive sample against the approximate index.
- [ ] Hash the ordered canonical call sequence with sorted argument keys and stable values, excluding transient call IDs. Check exact repetitions across semantically equivalent tasks. Record cross-instruction collisions for review. Never deduplicate all empty call sequences into one no-call row. Test two distinct clarifications, an exact duplicate and two similar tasks with different target IDs.
- [ ] Build normalized contiguous 13-word windows over training text and evaluation instructions. Drop training rows with any shared window. Include both branches of pairs and all public sources. Compare short instructions by exact normalized match. Exclude `pr_review` tasks, tools and obvious equivalent public review tasks. Record counts by source, split and reason.
- [ ] Keep policy and behavior counts separately. A multi-step parallel recovery case may satisfy three minima. Require observed behavior, including a genuine failed call followed by recovery, instead of trusting only template tags. Apply caps by domain-qualified template.

| Check | Rule for N accepted rows | At N = 6,000 |
| --- | --- | --- |
| No-call | ≥ ceil(0.15 N) | 900 |
| Clarification | ≥ ceil(0.10 N) | 600 |
| Parallel | ≥ ceil(0.15 N) | 900 |
| At least three calls | ≥ ceil(0.30 N) | 1,800 |
| Error recovery | ≥ ceil(0.10 N) | 600 |
| Each template | ≤ floor(0.02 N) | 120 |

Use the target denominator during proposal and recompute on the final population after every removal. At 6,000, at least 50 templates are needed even with perfect balance. Track feasible capacity before each batch. When a deficit remains, target eligible templates for that behavior and replace overrepresented rows deterministically.

## 3.5 Import public data with auditable lineage

Implement `importers/{when2call,xlam,toucan}.py`. Save source revision, config, original split, row key, generator provenance, license, conversion version and exclusion reason. Recheck source terms and generator provenance at acquisition. Quarantine unclear rows. Exclude Qwen-generated data, unidentified Toucan SFT rows, ToolACE and evaluation material.

| Input from the source plan | Conversion and cap | Unit test |
| --- | --- | --- |
| When2Call, CC BY 4.0 in source | Read `when2call_train_sft.jsonl` and `when2call_train_pref.jsonl` separately. Cap each at 3,000. Normalize direct answers and missing-argument questions. Verify common preference prefix | Reject reversed roles and a preference with different prompts |
| xLAM 60k | Sample 3,000 eligible training rows with fixed seed. Normalize function schemas and arguments. Preserve APIGen credit and the research-use caveat | Round-trip a single nested call. Produce an exclusion manifest if gated access or intended use is unresolved |
| Toucan-1.5M, Apache 2.0 in source | Allow Kimi-K2 and OSS only. Inspect the quality field and pin the highest accepted tier. Sample 6,000 combined. Extract Hermes tools from system text, preserve other instructions and link calls to results | Drop and count malformed declarations, unmatched results, unidentified config and prohibited generators |

Use the same canonical messages and tools for every family. For imported examples without an executable Temper backend, use an import envelope with `verification_scope=structural`, source-specific checks and nullable sandbox verdict. Never invent a passing verdict or sandbox hash. Store these shards separately from `verification_scope=sandbox`. Run structural, dedupe and overlap checks before sampling final counts. Report eligible shortfalls rather than padding with duplicates.

## 3.6 Run the campaign, review and freeze

```bash
uv run pytest tests/engine tests/importers
uv run temper-engine run --config configs/engine/fake.yaml --resume
uv run temper-cloud serve configs/jobs/teacher.yaml --provider modal
# Set the endpoint and model from the returned handle in the engine process.
uv run temper-engine run --config configs/engine/v0.1.yaml --resume
uv run temper-cloud stop teacher
uv run temper-engine validate --version v0.1
```

1. Run a small live batch covering all five training domains. Inspect raw and parsed calls, result links and cost. At the first hour compare observed aggregate output tokens/second with the source estimate of 1,500–2,500. Measure verified kept rows per billed hour including retries. Forecast remaining hours as remaining rows divided by this rate, adjusted for scarce quotas. Check cache hit rate, queue depth and latency before changing concurrency.
2. At each 500-row threshold draw 20 deterministic random rows from the new block. Persist the sample IDs before interrupting. Review correctness, evidence, permitted writes, policy, clarity and tool linkage. Stop idle serving during extended reviews. Resume with explicit accept, reject or investigate decisions. Twelve checkpoints yield 240 review slots at 6,000.
3. Separately draw a fixed random 200 from the final population for the publication audit. Record row IDs, reviewer decisions, defect categories and numerator. Require at least 180 correct. Preserve the original audit result if repairing a defect. Quarantine affected rows, refill quotas and re-audit the revised population. A verifier change invokes Plan 02 rescoring.
4. Write `data/v0.1/traj/train/part-00000.parquet` and ordered additional parts. Store structural imports, preference inputs and failures distinctly. Reserve `pairs/train/` and `grpo_prompts/train/` for versioned derivatives. Manifest fields include counts, quota cells, code and sandbox hashes, engine version, teacher revision and actual weight digest, sampling config, audit reference, license breakdown and shard checksums. Use a GGUF hash only for a real GGUF teacher.
5. Validate from a clean download in a staging revision. Confirm every Temper kept record replays, accepted IDs are unique, every shard hash matches, no excluded source survives and all quota tests pass. Tag the verified private `temper-data` revision `v0.1`. Derive future mixes by immutable parent digest.

## 3.7 Implementation sequence and recovery drills

### 03A. Pin one campaign before starting a server

Implement `temper_engine/config.py` and `configs/engine/fake.yaml` first. Keep the production configuration in `configs/engine/v0.1.yaml`. Accept a local store path and endpoint from the environment. Validate that the store is writable, the split policy matches M1 and no training task can select the review domain. Derive a campaign digest from immutable inputs. Keep concurrency, the serving address and retry counters out of that digest.

```yaml
campaign: temper-v0.1
split: train
seed: 3407
proposal_batch_size: 16
sample_temperatures: [0.3, 0.7, 1.0]
top_p: 0.95
top_k: 64
max_in_flight: 64
rollout_deadline_seconds: 120
target_verified: 6000
audit_every: 500
audit_sample: 20
backup_interval_seconds: 600
```

Add the actual teacher revision, fixture hash, schema version, quota rules, parser version and evaluation index digest before a live launch. Persist the fully resolved sanitized config. A changed parser or sampler should trigger explicit revalidation or a new campaign. A different provider address should reconnect to the same campaign.

### 03B. Construct the smallest reproducible graph

- [ ] In `tests/engine/test_graph.py` start with two distinct synthetic training tasks and three samples each. Script task A indices 0 and 1 as duplicate goldens, index 2 as a wrong write. Script task B index 0 as a correct clarification, index 1 as a prohibited call and index 2 as a transport timeout after all retries.
- [ ] Disable production quotas only for this named fixture. Expect six logical attempts, five scored, three successful before deduplication, one duplicate, two kept, two scored failures and one infrastructure failure. Select the smaller sample index for identical valid candidates. Assert exact surviving IDs and no contamination hits.
- [ ] Shuffle completion order several ways. Replay the same batch through a fresh process. Assert identical per-key outcomes and the same acceptance order. Make one node raise a backend programming error. Surface that exception as a broken batch instead of a policy failure.
- [ ] Force a one-row audit interval in a second fixture. Resume each interrupt once and resend the same decision. Assert the decision cannot be counted twice. Test an unknown decision ID and an invalid rejection reason.

Use an attempt ledger with a unique key on campaign, task, model revision and sample index. Store each network retry separately under that key. Attribute each terminal scored attempt to exactly one primary disposition while retaining all secondary diagnostic flags. Track pending, quarantined and deferred counts separately so the totals always reconcile.

### 03C. Validate local persistence at every crash boundary

Implement fault hooks in test code at the boundaries below. Start a child process with a temporary SQLite directory. Wait for the selected hook, stop the child, reopen the same directory and resume. Run the control without interruption using the same fake sampler.

| Interruption | Durable information | Expected restart action |
| --- | --- | --- |
| Proposal committed, no reply | Ordered task and sample keys | Submit only the missing keys |
| Network reply received but not stored | Attempt marked in flight | Reissue the same logical key, count any extra network request |
| Raw reply saved before verification | Payload and content digest | Recompute verdict without a teacher request |
| Audit pending | Sample IDs, block number and decision state | Redisplay the same rows without advancing quotas |
| Ledger committed before graph checkpoint | Batch ID and accepted rows | Advance the graph without inserting again |
| Partial Hub snapshot | Prior valid manifest | Restore that revision, identify lost local progress and replay |

Run `PRAGMA integrity_check` on the restored databases. Compare sorted attempt keys, primary dispositions, accepted payloads, quota totals, cursor, audit decisions and final manifest counts. Save the comparison under `docs/results/m2/recovery.json`. Mark a repeated external request as a cost event even when persisted results remain unique.

### 03D. Test selection math, imports and provenance

- [ ] Use a target of 100 in `tests/engine/test_quotas.py`. At 14 direct answers, 10 clarifications, 15 parallel, 29 multi-step and 10 recoveries, two deficits remain. With two replaceable surplus rows, select one direct and one multi-step candidate. A third row from a template already at two must be deferred. Recompute deficits after removing any selected overlapping case.
- [ ] Test exact threshold behavior using explicit shingle sets with 17 shared elements in a union of 20. Include a second candidate at 16/20. Check the precise Jaccard decision independently of the approximate candidate search. Save dedupe method, tokenization version, hashes and winning row ID for each removal.
- [ ] Construct a 13-word evaluation instruction and embed it in a teacher prompt, a Toucan transcript and the rejected branch of a preference. Reject all three. Retain a distinct example with only 12 overlapping words if no other exclusion applies. Test punctuation, case and repeated whitespace.
- [ ] Create tiny local importer fixtures under `tests/importers/fixtures/` containing one valid row and one rejection for every supported config. Verify an accounting equality for each revision. Raw rows equal structurally rejected, provenance-excluded, overlap-excluded, duplicate, surplus and selected rows combined. Apply these reasons in a fixed order.
- [ ] Read exported Parquet into a clean process and reconstruct messages and tool arguments. Include empty tool lists, nullable fields, different argument types for different tools and Unicode. If Arrow cannot represent varying argument shapes reliably, use a deterministic JSON encoding for argument objects and test the adapter at both ends.

### 03E. Execute a measured pilot and the real audit

For the first live pilot use one distinct task for each of five domains and each of must-call, no-call and clarify. This yields 15 tasks and 45 logical attempts. Check that every domain returns a valid tool schema and every task has three terminal dispositions. Review raw output for parser failures before adjusting difficulty or quotas. Use subsequent batches to reach the per-template routing sample size.

At the first audit export a private review sheet with trajectory ID, task text, original evidence, attempted calls, final answer and reviewer fields. Record separate decisions for task interpretation, correct end state, side effects, grounded final answer and policy compliance. Require all applicable fields to pass. Mark ambiguous tasks for adjudication. Preserve declined examples and never substitute an easier sampled row.

Measure remaining cost from observed yield. For example, 600 eligible rows in 30 billed minutes implies 1,200 per hour. With 5,400 still needed, forecast 4.5 additional hours before allowing for quota scarcity. This illustrative rate would exceed the initial four-hour allowance. Inspect rejection distribution and throughput before scheduling more work.

### 03F. Seal a dataset another session can load

Produce `data/v0.1/manifest.json` with a `files` entry per shard containing path, rows, ordered ID digest, byte digest, split, verification scope, source, license reference and schema version. Include the accepted training task list, coverage counts, rejected counts, exact importer revisions, campaign identity, audit decision digest and signed-off numerator. Keep reviews and private failures outside the public artifact list.

- [ ] In `tests/engine/test_release.py` stage a tiny version, download to a new directory, validate checksums and replay all sandbox rows. Delete one shard, change one stored verdict and introduce one duplicate ID in separate copies. Each must fail validation with a specific message.
- [ ] Generate `docs/results/m2/eligibility.json` listing actual usable pool counts for the M4 mix, M3 curve sample and M5 preference input. Report any shortfall by family length once tokenizers are available. A larger raw pool cannot substitute for a verified count.
- [ ] Record the exact tag-to-commit mapping and store restore instructions. Never retarget an audited version to different bytes.

## M2 exit record

- [ ] Save the crash comparison, throughput ledger, audit results, quota table, overlap report and source exclusions in `docs/results/m2/`.
- [ ] Hand [Plan 04](04-training-math-and-sft.md) the immutable ≥6,000 verified rows, separate import pools, a fixed 1,000-row When2Call training sample and a reproducible selection seed. Supply [Plan 05](05-dpo-and-grpo.md) with the replay API and eligible training task manifest.

## Close the session

- [ ] Reconcile the six step IDs with the evidence in the [Plan 03 handoff](handoffs/03-data-engine-and-dataset.md). Write measured outcomes separately from targets. Document failures, skipped checks and changed paths.
- [ ] M3 arithmetic can start on CPU. Its curve comparison needs the 1,000 vetted rows. Production SFT depends on audited data, clean imports and the M1 baselines. If only a source pool is short, name the exact mix affected and keep the other outputs available.
- [ ] Save the handoff with the implementation changes. Verify that its reproduction commands and evidence references work from the repository root. End with a link to that document and the next unfinished action.
