# 06 · Merge, quantize, evaluate and release Temper

**M7 · Weeks 11–12 · About 2 GPU hours for builds plus CPU merge time.** Budget scoring against the shared evaluation allowance. Deliver three traceable final model lines, a versioned dataset, reproducible comparisons and a write-up that distinguishes achieved results from targets.

[Source plan](../project-plan/Temper%20execution%20plan.md) · [Previous — DPO and GRPO](05-dpo-and-grpo.md) · [Return to the roadmap](01-foundation-and-cloud.md)

## Starting or resuming this plan

Read the [incoming handoff](handoffs/05-dpo-and-grpo.md) and check the inputs you will use against the recorded revisions. Open the [Plan 06 handoff](handoffs/06-export-and-release.md) before editing. If work has started, verify its last successful check and continue from the first unfinished step. Use the step IDs 06A–06F below to record progress. Treat all proposed filenames, CLI options and example values as implementation targets until verified.

**Session deliverable.** Update the linked handoff in place after every work session, including partial execution or a blocked run. Record the code revision or uncommitted changes, actual tests, evidence paths, live resources and exact next action. A chat summary alone cannot carry this state into a fresh session.

**Execution order**

Use the numbered sections as design references while working through these six steps. Record a checkpoint after each step and before stopping a paid job.

| Step | Work | Reference sections |
| --- | --- | --- |
| [06A](#06a-build-an-artifact-register-with-unambiguous-parents) | Candidate ancestry and 14 scored artifact IDs | 6.1 |
| [06B](#06b-rehearse-the-merge-without-loading-a-production-model) | Independent merge and clean-load proof | 6.2 |
| [06C](#06c-prove-one-small-export-through-every-runtime) | Quantized derivatives and calibration | 6.3 |
| [06D](#06d-automate-the-template-and-scoring-checks) | Runtime templates, matrix completeness and tolerance | 6.4–6.5 |
| [06E](#06e-generate-the-report-from-a-clean-checkout) | Report, cards, source rights and staging | 6.6–6.7 |
| [06F](#06f-rehearse-interruption-and-complete-the-final-handoff) | Release verification, cost closeout and maintenance | 6.7 |

## 6.1 Freeze the release candidates

Start a release manifest under `docs/results/m7/`. Use a stable release ID and a staging revision per model. Reference immutable Hub commits for model weights, adapters and data. Keep training recovery branches private. An adapter can be built for diagnosis even if its scientific target was missed. Mark its status in the results and keep the failure visible.

| Candidate | Base and adapter lineage | Reference for export quality | Required builds to score |
| --- | --- | --- | --- |
| Gemma 4 31B | Original full-precision base → M4 SFT | FP8 on one 48 GB device | FP8, AWQ 4-bit, GGUF Q8_0 and Q4_K_M |
| Ministral 3 14B | Original model → M4 SFT → M5 DPO | bf16 | bf16, FP8, AWQ 4-bit, GGUF Q8_0 and Q4_K_M |
| Gemma 4 E4B | Original model → M4 SFT → M6 GRPO | bf16 | bf16, FP8, AWQ 4-bit, GGUF Q8_0 and Q4_K_M |

- [ ] Confirm selected checkpoint IDs, base repository and revision, adapter type, target modules, rank, alpha, tokenizer, template, special tokens, data tags, code, training image, sandbox and suite hashes. Reject a missing dependency or mismatched vocabulary size.
- [ ] Inspect how M5 and M6 saved weights. If the final adapter continued updating the SFT parameters, merge the final adapter once. If it is a separate delta, reproduce the recorded composition order and compare with the live policy. Guard against applying the SFT change twice.
- [ ] Reproduce one M4 or M5/M6 dev trace per parent before conversion. Save rendered prompt bytes, input IDs, stop IDs, tool call and verdict. Isolate any difference in prompt handling, backend version or model loading before comparing exports.
- [ ] Estimate disk for inputs, bf16 output, temporary conversion, quantized artifacts and checksums. Schedule one model at a time. Retain verified source revisions before cleaning temporary copies. Include CPU RAM, storage and billed startup in the cost ledger.

## 6.2 Merge adapters into full-precision weights

Implement `packages/export/merge.py` with a config-driven load, inspect, merge, save, reload and validate sequence. Reuse the M0 CPU job extension for `configs/jobs/merge_gemma4_31b.yaml`. Keep provider-specific code inside `temper_cloud`.

1. Resolve the original base weights independently from the training checkpoint. Load a clean bf16 base. For Ministral follow the validated FP8-to-bf16 loading path from M4 and document that source precision. Never merge into a 4-bit training copy or its dequantized approximation.
2. For 31B reserve at least 96 GB CPU RAM. The source estimates about 62 GB for bf16 parameters alone. Measure peak resident memory and free disk before a full save. Use sharded loading and writing if necessary. Stop on memory pressure before producing a partial publishable directory.
3. Load the selected adapter, check module names, dimensions, dtype and scale, and reject unexpected missing keys. Confirm all expected language projections have deltas. Compare frozen components to the original base. Preserve tied weights and model-specific configuration.
4. Run a fixed dev prompt set with the adapter active on this clean base. Capture selected next-token logits, greedy tokens and decoded calls. Merge in evaluation mode and rerun the identical inputs. Separate merge error from any difference caused by changing the original QLoRA training representation.
5. Save to a temporary directory with model shards, index, tokenizer or processor, generation config, chat template, special-token mapping and provenance. Reload in a clean process without adapter files. Check tensor shapes, finite values, tied embeddings, expected parameter count and absence of live LoRA modules.
6. Compare pre-merge and reloaded outputs with a recorded numerical tolerance established on a small bf16 fixture before the production merge. Report max absolute logit difference and token disagreements. Investigate call or stop-token changes before conversion. Mark complete only after checksums verify.

**Early reuse.** If vLLM cannot attach the 31B adapter to an FP8 base in M4, use this merge and the next FP8 procedure for that checkpoint. Preserve its own checkpoint-specific manifest. Account for the additional build time.

## 6.3 Produce four derivatives per model

Build each derivative from the validated merge. Pin converter revision, image digest, config, calibration data when used, device and build command. Hash every output shard. A resumed conversion must validate input and config digests before skipping work.

| Script and output | Procedure | First validation |
| --- | --- | --- |
| `gguf.py` · Q8_0 | Verify architecture support in the locked llama.cpp converter or Unsloth GGUF path. Convert the clean merge to a supported high-precision intermediate, then quantize | Read metadata and load in llama-server. Compare token IDs and template |
| `gguf.py` · Q4_K_M | Quantize directly from the same high-precision intermediate | Check actual tensor types and expected vocabulary, exercise multiple calls |
| `quantize.py` · FP8 | Use the qualified llm-compressor recipe, document scaling and excluded layers, shard or offload 31B as needed | Serve on Ada through vLLM. Confirm requested precision and measured peak VRAM |
| `quantize.py` · AWQ 4-bit | Freeze a representative calibration set from training only. Record IDs, sequence lengths, algorithm settings, group size and skipped modules | Verify quantization metadata, loader compatibility and tool-call decoding |

- [ ] Test architecture support on one small conversion before committing the full budget. If unsupported, capture the failing operator or missing metadata, try the alternate source-listed converter and rerun the prompt tests. Record an unavailable format explicitly if both paths fail.
- [ ] For calibration choose a reproducible sample from permitted training sources spanning short direct answers, clarification, nested arguments, multi-turn tool results and long contexts. Check the 13-gram index, training split and absence of `pr_review`. Keep evaluation traces out of calibration.
- [ ] For each derivative record bytes on disk, conversion time, peak host RAM, peak VRAM, model loader version, supported context and the reference artifact hash. Add a small loader test that fails if a server silently loads the unquantized parent.
- [ ] Keep E4B caching enabled and thinking disabled. Carry the native Ministral parser and model-specific EOS handling. Verify the 31B reference fits the target card. Describe its baseline explicitly as FP8 when reporting gaps.

## 6.4 Prove that exported prompts mean the same thing

Create `tests/export/fixtures/` with canonical inputs covering plain text, clarification, tool declarations, nested strings with quoting delimiters, two parallel calls, tool results, recovery after an error, Unicode and a long multi-turn conversation. Include a case ending immediately before assistant generation.

- [ ] Generate expected prompt bytes and IDs from the M4 tokenizer's `apply_chat_template` using the exact system text, tool ordering and generation flags. Save the decoded representation with escaped whitespace.
- [ ] Extract the embedded GGUF template and render through the serving path. Compare bytes, token IDs, BOS count, EOS/turn markers, tool delimiters and assistant prefix. Locate the first differing byte and token. Check accidental double rendering if both client and server accept chat messages.
- [ ] Run a short generation on each format. Parse with the family parser, execute calls through the M1 sandbox and compare typed arguments, tool results, termination and final verdict. Distinguish template mismatches from actual model output differences.
- [ ] Add a deliberate EOS change and a missing tool declaration as negative controls. Ensure the test catches both. Repair conversion metadata and rebuild affected files before spending the full evaluation allocation.

## 6.5 Score the export matrix and decide eligibility

Implement `configs/eval/exports.yaml` for **14 model/format combinations**. Use the M1 runner, test set of 300 and heldout set of 100. A greedy pass alone implies 5,600 episodes. Adding three reliability attempts to every combination would bring the total to 22,400. Estimate runtime from measured episode throughput before scheduling. Prioritize complete greedy comparisons for all formats and the full M1 suite for stage results. Label optional reliability coverage explicitly.

1. Run one server at a time through the launcher. Use vLLM for bf16, FP8 and AWQ, llama-server for GGUF. Bind each result to the serving binary, artifact revision, actual precision, context, parser, request options and suite hash.
2. Submit a small fixed dev probe before the scored run. Check parse rate, cold-start memory and stop behavior. Retain failures. Never switch templates or tune sampling during the frozen suite.
3. Score every task once greedily, retrying only infrastructure errors with the original key. Persist per-task generations, parsed messages, state hashes, verdicts, token counts and latency. Reconcile 300 and 100 complete unique records per build. Stop each endpoint and reconcile its bill.
4. Compute paired differences on matching task IDs using 10,000 bootstrap samples. Print both raw scores, candidate minus reference in percentage points, 95% interval, n, seeds, dataset revision and suite hash. Report no-call, invalid tools, step overhead and two or three representative regressions per format.
5. Apply the source's two-point tolerance independently to **AWQ and Q4_K_M** on each split. Interpret this as a maximum loss of 2 percentage points. An improvement passes. Require candidate minus reference ≥ −2.00 on unrounded point estimates. Publish uncertainty alongside the threshold. Report Q8_0 and FP8 deltas as well.
6. For example, a 78/100 heldout reference and 76/100 candidate meet the tolerance. A 75/100 candidate misses. On 300 test tasks a net loss of six successes is exactly two points. Never offset a heldout miss with a test gain.

When a format falls short, compare failed task IDs against the reference. Check prompt equality, parser errors, EOS, context and calibration coverage in that order. Validate repairs on dev, assign the rebuilt artifact a new digest and retain prior results. Mark incomplete or failed comparisons in the release matrix. Do not claim the export target until all required comparisons pass.

## 6.6 Assemble the scientific report

Generate the main table directly from evaluation manifests using `temper_eval/report.py`. Save machine-readable data with the rendered table. Fill every row with measured values or a reason for missing data. No synthetic numbers in the release.

| Family | Required stage rows | Comparisons to explain |
| --- | --- | --- |
| Gemma 4 31B | Base, SFT | Hard subset, FP8 serving and generalization |
| Ministral 3 14B | Base, SFT, DPO | Reliability changes and chosen likelihood |
| Gemma 4 E4B | Base, SFT, GRPO | Data-size curve, two ablations and reward behavior |

- [ ] Include test success@1, heldout success@1, heldout pass^3, no-call accuracy, BFCL v4 subset and strict IFEval for all eight rows. Include When2Call, per-domain diagnostics and efficiency in supporting tables. Show paired intervals and the M4, M5 and M6 acceptance decisions.
- [ ] Add the E4B 2k/4k/8k comparison, rank and no-call ablations, M3 parity evidence, GRPO component curves and three observed reward-hacking reports or a clearly identified shortfall. Explain selection rules, verifier revisions and any contamination exclusions.
- [ ] Publish the full export table separately with reference precision, sizes, score differences, hardware and runtime. Include the actual GPU hours by milestone, provider, failed runs, CPU, storage and total spend. Compare with the original 40–50 GPU-hour estimate. Use a title reflecting observed hours.
- [ ] Identify limitations including the 100-task heldout sample, precision differences, unavailable sources, untested formats, schedule differences in ablations and possible pretraining overlap. Keep Olmo control, multi-turn RL, distillation, adapter merging, voice, async GRPO and external operator feedback in future work.

## 6.7 Stage, validate and publish

- [ ] Implement `packages/export/cards.py` using the manifests. Make a model card for each family and variant with original base and revision, lineage, objective, data versions, source credits, training settings, license references, template and parser, load example, memory measurements, evaluation intervals, limitations and failure examples.
- [ ] Create a dataset card with generation procedure, verification scopes, fields, splits, row counts per source and license, quota and audit results, dedupe settings, contamination policy and intended use. Include When2Call attribution, xLAM/APIGen credit and research-use caveat, Toucan config provenance and excluded sources.
- [ ] Verify current terms for each source, derivative and weight before release. Distinguish permission to train from permission to redistribute rows or weights. Keep restricted rows private and publish permitted manifests or reconstruction instructions where appropriate. If a model requires a different training mix, create a new lineage and re-evaluate before claiming equivalent results.
- [ ] Scan the staging repositories for credentials, private logs, unintended reasoning traces, raw review material, optimizer states, cache paths and evaluation answers. Publish only selected files. Keep the original private recovery and data repositories intact.
- [ ] Test a fresh Hub download from each staging revision. Verify all checksums, run the card's loading example, render a known prompt, make a tool call and reproduce a saved dev verdict. Regenerate results from the attached evidence and check every card link.
- [ ] Tag validated revisions and publish the permitted models, dataset and write-up on the Hub under the intended namespace and visibility. Record immutable URLs, commit IDs, hashes and timestamps. Verify access as an intended reader. If a defect appears, mark the affected revision superseded, point users to the last validated revision and issue a corrected version with a change log.

## 6.8 Implementation sequence and release rehearsals

### 06A. Build an artifact register with unambiguous parents

Create `configs/export/{gemma4_31b,ministral3_14b,gemma4_e4b}.yaml` and `docs/results/m7/release.json`. Read the M4 selection file and both M5/M6 decisions. Resolve each adapter once by repository, immutable revision and file digest. Enforce that any declared parent is present and that ancestry terminates at the expected original model.

Use one record per output with an artifact ID, parent IDs, build config hash, converter revision, input and output digests, precision, path, loader command, validation status and score references. The following ID grid is the proposed set of scored outputs. There is also an intermediate bf16 31B merge for conversion.

| Model | bf16 | FP8 | AWQ | Q8_0 | Q4_K_M |
| --- | --- | --- | --- | --- | --- |
| Gemma 4 31B | CPU merge only | `g31-fp8` | `g31-awq` | `g31-q8` | `g31-q4` |
| Ministral 3 14B | `m14-bf16` | `m14-fp8` | `m14-awq` | `m14-q8` | `m14-q4` |
| Gemma 4 E4B | `e4-bf16` | `e4-fp8` | `e4-awq` | `e4-q8` | `e4-q4` |

Test a missing parent, a circular ancestry record, an adapter from the wrong model, stale tokenizer digest and a continued SFT adapter mistakenly applied twice. Require explicit classification of an exploratory checkpoint. The packager must preserve its status on the card.

### 06B. Rehearse the merge without loading a production model

- [ ] In `tests/export/test_merge.py` reuse the M3 rank-one adapter with input `[2,3]` and expected merged prediction `[-2,1]`. Save to a temporary directory, remove the adapter source from the load path and reload. Confirm no adapter modules are needed. Detect a second application of the same delta.
- [ ] Add a small model with tied embeddings and a separate frozen component. Merge projections and compare the untouched component digest, tied storage or documented tie restoration, vocabulary count and first generation token. Deliberately drop a shard from a copy. Require validation to fail before conversion starts.
- [ ] Write a host memory estimate for base tensors, adapter, converter scratch space and output buffers. Reserve disk for the complete next artifact before removing the previous temporary build. If a 31B dry run exceeds available workspace, switch to sharded processing and measure again.
- [ ] Save `docs/results/m7/merges/<model>.json` with the pre-merge and reloaded trace IDs, dtype checks, tolerance, largest error, observed token mismatches and clean-load command. Mark an unexplained mismatch for investigation.

### 06C. Prove one small export through every runtime

Start with E4B. Build the bf16 reference, then one high-precision GGUF intermediate, Q8_0 and Q4_K_M derivatives, FP8 and AWQ. Verify support for this architecture separately for every converter. After the small-model rehearsal, run the equivalent checks independently on Ministral and 31B. Reuse the M4 FP8 artifact only if its source adapter and build configuration exactly match.

For AWQ start with a proposed 128 unique training-only calibration rows. Assign 24 each to no-call or clarification, single-call, multi-step and parallel categories, 16 to recovery and 16 to long-context examples. Resolve overlapping memberships once per row. Check final length coverage, source eligibility and zero overlap with evaluation. Store selected IDs, seed, tokenizer revision and sequence limit. If a family needs a different calibration budget, record an independent manifest.

| Failure injection | Recovery to verify |
| --- | --- |
| Converter stops halfway through a shard | Incomplete directory is never marked ready, restart only the failed derivative |
| Converter revision changes | Invalidate dependent outputs while preserving the merged parent |
| Calibration input changes | Rebuild calibrated outputs and flag dependent scores for refresh |
| Server reports a different loaded model | Abort the probe and record the actual identity before shutdown |
| Quantizer leaves a layer unconverted | Compare against the explicit excluded-layer list and inspect unexpected precision |

### 06D. Automate the template and scoring checks

- [ ] Create `tests/export/test_template_parity.py` with canonical fixture IDs for direct, clarify, single, parallel, nested, recovery, Unicode and long-context prompts. For every supported runtime save the first mismatch offset, expected and observed token IDs, decoded context and stop markers. Exclude these examples and all evaluation data from calibration.
- [ ] In `tests/export/test_matrix.py` materialize all 14 artifact IDs and join them with the frozen task list. Require 4,200 test and 1,400 heldout greedy result keys. Build an index of missing keys. Resume only a missing result or an explicitly invalidated revision. Conflicting successful rows under one key must fail validation.
- [ ] Test threshold logic using integer counts. With equal denominators, accept when `100 × (candidate_successes − reference_successes) >= -2 × n`. Cover 76 versus 78 of 100, 75 versus 78 of 100, 234 versus 240 of 300 and 233 versus 240 of 300. Expect pass, miss, pass and miss. Reject mismatched task IDs even when counts agree.
- [ ] Compute 12 required tolerance decisions from three families, two 4-bit formats and two splits. For each store reference ID, signed gap, confidence interval, task count, status and trace of every changed outcome. Confirm a missing result stays incomplete and cannot become a zero-loss comparison.

### 06E. Generate the report from a clean checkout

Use `tests/export/test_cards.py` to render from a fixture release manifest with one missed metric, one unavailable format and a restricted data source. Assert that the generated text identifies all three correctly. Add a check for missing source credit, links to private review material, unresolved placeholders, card/model ID mismatch and stale metric values after a rerun.

- [ ] Render `docs/results/m7/stages.csv` with eight model-stage rows and `exports.csv` with 28 artifact/split rows. Ensure every displayed statistic can be reproduced from immutable raw evidence. Recompute at full precision before rounding for display.
- [ ] Split the release inventory into model files, dataset files, report assets and private supporting evidence. Use an explicit upload allowlist. Check every referenced shard exists and that published examples do not reveal internal evaluation labels, credentials or restricted records.
- [ ] Generate a file-by-file checksum list and test it after downloading the staged revision in a fresh cache. Run the card's example in that environment. Record loader versions and any platform-specific assumptions needed to reproduce it.

### 06F. Rehearse interruption and complete the final handoff

Before publishing, simulate a session ending after a staging upload but before tag creation. On restart locate the exact staged commit, verify the inventory and confirm whether the intended tag exists. If the tag already identifies this revision, resume verification. If it identifies different bytes, assign a distinct corrected version. Avoid a duplicate release caused by a lost response.

After publication record the canonical URL, repository type, visibility, tag, immutable revision, checksum file, first successful reader test and known limitations for every released repository. Keep a list of withheld items with reasons. Recheck the cost ledger and provider terminal states. The outgoing handoff should let a later session reproduce one score, load a selected artifact and identify precisely which outputs need rebuilding after a converter or verifier change.

### Proposed acceptance commands

```bash
uv run pytest tests/export tests/evalkit
uv run temper-cloud run configs/jobs/merge_gemma4_31b.yaml --provider runpod
uv run python packages/export/gguf.py --config configs/export/gemma4_e4b.yaml
uv run python packages/export/quantize.py --config configs/export/ministral3_14b.yaml
uv run temper-eval run --matrix configs/eval/exports.yaml --resume
uv run temper-eval report --stage release
uv run python packages/export/cards.py --manifest docs/results/m7/release.json
```

These illustrate individual jobs. Run both conversion scripts for every candidate in the appropriate environment after its merge passes. Track progress against the 14-entry matrix.

## Final acceptance record

| Evidence | Required check |
| --- | --- |
| M0 recovery | CPU CI and provider payloads pass, step 31–50 loss error ≤1e-4 |
| M1 evaluation | Six domains, ≥60 tools, ≥120 templates, all goldens, fixed suites and three bases |
| M2 data | ≥6,000 verified, quota and resume checks, ≥180 of 200 correct |
| M3 mathematics | Parity within 1e-3, gradchecks, curves and derivation |
| M4 SFT | Both success intervals positive per model and IFEval loss ≤2 points |
| M5 DPO | Reliability interval positive and in-domain success preserved |
| M6 GRPO | Heldout interval positive, reward and success evidence, three documented fixes |
| M7 release | Required quantization comparisons within tolerance, verified Hub artifacts, cards, report and cost reconciliation |

For each row record pass, missed or incomplete, evidence path, run IDs and any decision to revisit. Close all billable jobs, verify no idle endpoint remains and retain the exact manifests needed to reproduce the published results.

## Close the session

- [ ] Reconcile the six step IDs with the evidence in the [Plan 06 handoff](handoffs/06-export-and-release.md). Write measured outcomes separately from targets. Document failures, skipped checks and changed paths.
- [ ] Distinguish locally built, staged, published and independently downloaded artifacts. List each missing scientific or publication target explicitly. Close out confirmed costs and record a reproducible maintenance action if any follow-up remains.
- [ ] Save the handoff with the implementation changes. Verify that its reproduction commands and evidence references work from the repository root. End with a link to that document and the next unfinished action.
