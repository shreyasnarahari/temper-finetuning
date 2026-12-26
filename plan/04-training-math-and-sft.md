# 04 · Verify the training math and fine-tune three models

**M3 · Weeks 5–6 · M4 · Weeks 6–8.** Budget about 1 GPU hour for the SmolLM3 comparison and 12–15 for SFT including ablations. Account for scoring in the shared evaluation allowance.

[Source plan](../project-plan/Temper%20execution%20plan.md) · [Previous — dataset](03-data-engine-and-dataset.md) · [Next — DPO and GRPO](05-dpo-and-grpo.md)

## Starting or resuming this plan

Read the [incoming handoff](handoffs/03-data-engine-and-dataset.md) and check the inputs you will use against the recorded revisions. Open the [Plan 04 handoff](handoffs/04-training-math-and-sft.md) before editing. If work has started, verify its last successful check and continue from the first unfinished step. Use the step IDs 04A–04F below to record progress. Treat all proposed filenames, CLI options and example values as implementation targets until verified.

**Session deliverable.** Update the linked handoff in place after every work session, including partial execution or a blocked run. Record the code revision or uncommitted changes, actual tests, evidence paths, live resources and exact next action. A chat summary alone cannot carry this state into a fresh session.

**Execution order**

Use the numbered sections as design references while working through these six steps. Record a checkpoint after each step and before stopping a paid job.

| Step | Work | Reference sections |
| --- | --- | --- |
| [04A](#04a-lock-down-the-scratch-modules-before-touching-a-large-model) | Manual LoRA fixture and PEFT gradients | 4.1 |
| [04B](#04b-prove-alignment-clipping-and-normalization) | Masked DPO and GRPO parity, SmolLM3 curves | 4.2 |
| [04C](#04c-materialize-exact-examples-and-family-specific-masks) | Immutable mixtures, subsets and render snapshots | 4.3–4.4 |
| [04D](#04d-qualify-the-trainer-on-one-device) | Trainer qualification, memory and restore proof | 4.5 |
| [04E](#04e-schedule-checkpoints-by-global-progress) | Three SFT runs and two E4B ablations | 4.5–4.6 |
| [04F](#04f-deliver-a-reproducible-checkpoint-decision) | Dev selection, paired scores and parent transfer | 4.6 |

**Entry and order.** Start scratch math on CPU while M2 generates data. Wait for vetted When2Call train rows before the curve comparison. Require the M1 base evaluations, M2 frozen dataset and M3 parity evidence before full SFT. Work under `packages/train/src/temper_train/` unless a path specifies otherwise.

## 4.1 M3 — implement and independently test LoRA

- [ ] Create `scratch/lora.py`. For a frozen linear weight W with shape `[out,in]`, allocate A `[r,in]` and B `[out,r]`. Use Kaiming-uniform A, zero B and scale `alpha/r`. Preserve the frozen bias. Compute `linear(x,W,b) + (alpha/r) × linear(linear(dropout(x),A),B)`. Reject nonpositive rank.
- [ ] Add an injector for `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj` and `down_proj`. Enumerate matched module paths and shapes. Check trainable parameter count against the sum of `r × (in + out)`. Freeze embeddings, heads and vision modules. Detect empty or duplicate matches.
- [ ] Add merge and unmerge guards for evaluation. Apply `(alpha/r) BA` once to a full-precision weight. Disable the residual path while merged. Restore the original weight on unmerge. Test repeated calls, save/load and non-square projections. Reject merging directly into quantized storage.
- [ ] Create CPU fp32 twins from the same initial state, one scratch and one PEFT. Set identical A, B, scale, dropout zero, inputs and labels. Compare logits, loss, input gradients and each A/B gradient using maximum absolute difference. Verify frozen weights receive no gradients.
- [ ] Run once with zero B, where the initial A gradient should vanish, then repeat with fixed nonzero B so incorrect A gradients become visible. Run double-precision `torch.autograd.gradcheck` on a two-layer toy network with differentiable A and B inputs. Keep finite differences separate from the fp32 reference test.

## 4.2 M3 — verify masked log probabilities, DPO and GRPO

Implement `scratch/dpo_loss.py` around a common causal token log-probability function. Shift logits left of target labels, gather the target token after log-softmax and sum over assistant continuation tokens only. Substitute a safe gather index at ignored positions before masking. Exclude shared prompt, padding and tool responses. Reject sequences with no scored tokens.

```text
delta_chosen   = log pi(chosen | prompt)   - log ref(chosen | prompt)
delta_rejected = log pi(rejected | prompt) - log ref(rejected | prompt)
margin         = beta * (delta_chosen - delta_rejected)
loss           = mean(-logsigmoid(margin))
```

- [ ] Hand-check a pair where policy and reference match. Expect zero margin and loss ln(2). With deltas 2 and −1 at beta 0.1, expect margin 0.3 and loss about 0.554355. Swapping branches negates the margin. Raising chosen probability alone must lower loss.
- [ ] Build eight varied pairs covering padding, unequal lengths, one token, multiple assistant turns, tool results, a clarification and different final tokens. Feed identical token IDs and masks to scratch and TRL `DPOTrainer` with `loss_type=["sigmoid"]` and beta 0.1. Verify the trainer actually consumes the same mask, instrumenting its log-probability path if needed.
- [ ] Compare per-example chosen/rejected log probabilities, detached reference values, rewards, mean margin, scalar loss and trainable gradients. Run float64 gradcheck on the toy model with a fixed reference. Test numerical stability on large positive and negative margins.
- [ ] Write `docs/results/m3/dpo-derivation.md` in one page. Begin with expected reward minus beta times KL to the reference. Normalize the optimal policy, express reward using the log ratio and prompt-only normalizer, cancel that term between responses, and apply the pairwise logistic likelihood. Explain which parameters receive gradients.

For `scratch/grpo_math.py` construct two prompts with equal-sized completion groups and unequal token lengths. Match the locked trainer's standard deviation convention, stabilizer, clipping sides, truncation mask and normalization. Save those choices with the fixture.

1. Compute each group's centered rewards divided by its stabilized standard deviation. A constant-reward group has zero advantages. Include a group with both signs.
2. Compute token ratios `exp(logp_current - logp_old)`. Use the smaller of ratio times advantage and clipped ratio times advantage. For the M6 configuration clamp to [0.8, 1.28]. Include ratios below, inside and above the interval.
3. Negate the masked surrogate sum and divide by the total eligible completion token count over the effective batch for DAPO. Exclude prompt and masked truncations. Skip a batch with zero eligible tokens and record why. Start with beta zero.
4. Compare intermediate tensors, logged loss and gradients against a two-prompt TRL run. Test splitting the group workload into microbatches still gives the same effective update. Include a fixture where averaging sequence means would give a different answer.

### M3 curve comparison and exit

- [ ] Freeze the same 1,000 vetted When2Call SFT rows, order, tokenizer, initialization, LR, optimizer, precision, seed and step schedule for two SmolLM3 3B runs on the cheapest compatible 48 GB card. Start both from clean weights, copy the adapter initialization and change only the LoRA implementation.
- [ ] Save unsmoothed step losses and first-step gradients. Overlay losses on identical axes, calculate absolute differences and identify the first divergent batch. Investigate persistent separation with a deterministic fp32 replay. Report measured differences separately from the CPU tolerance.
- [ ] Require all reference parity checks within `1e-3`, successful gradchecks, overlapping curves and the derivation. Save reference versions, maximum errors, raw traces and plot under `docs/results/m3/`.

## 4.3 M4 — construct versioned SFT manifests

Implement `data/mix.py` and `data/splits.py`. Read `v0.1` by immutable revision. Select rows without replacement using seed 3407. Save ordered IDs, source, parent digest, token lengths by family, inclusion reasons and exclusions. Never mutate the parent tag.

| Source | `sft-v1` rows | Selection rule |
| --- | ---: | --- |
| Verified Temper | 4,800 | Verified successes only, balanced by domain and behavior |
| Toucan | 1,600 | Eligible Kimi-K2 and OSS multi-turn rows |
| When2Call | 800 | Training SFT only, prioritize direct answers and clarification |
| xLAM | 800 | Eligible credited function calls with documented use scope |
| Total | 8,000 | Complete, unique, screened rows |

- [ ] Apply M2 dedupe and evaluation overlap checks across sources. Compute behavior counts and template ceilings again. For 8,000 aim for ≥1,200 no-call, ≥800 clarify, ≥1,200 parallel, ≥2,400 multi-step and ≥800 recovery. Report coverage and unknowns by source. Never infer success from missing annotations. Use known Temper templates for the template cap and report their distribution within the Temper subset too.
- [ ] If a source is unavailable, excluded or short, report the deficit and create a separately named candidate mix with explicit revised counts. Keep the original experiment definition intact. Confirm eligibility for the intended use before spending compute.
- [ ] Derive a 6,000-row nested subset for 31B. Rank eligible examples by low teacher pass rate, complexity and no-call coverage with seeded tie breaks. Recheck minimum counts of 900, 600, 900, 1,800 and 600 respectively and cap each template at 120. Preserve the parent IDs and report the actual source mix.
- [ ] Enforce family length limits by rendering before final selection. Replace overlength rows from the same eligible pool, recording replacements. Never truncate through a call or remove the target. If the 31B subset needs more suitable rows, rebuild its parent with the same selection rules before freezing.
- [ ] Choose a fixed 4,000-row first prefix for E4B to support rank comparison. Save a second matched list replacing no-call examples with non-no-call rows of similar source, length and difficulty where possible. Preserve clarification rows. Report changed distributions and the intentional no-call quota exception.

## 4.4 Render every family and inspect labels

- [ ] In `data/render.py` use the pinned tokenizer and template for each family. Use `gemma-4-thinking` for 31B with `enable_thinking=False` and `gemma-4` for E4B. Use Ministral's native tool format and parser. Drop teacher thinking from normal training. Keep tool declarations and role order identical to inference.
- [ ] Build `data/masking.py` using assistant spans from rendering. Compare with Unsloth `train_on_responses_only` on real examples. Set labels to −100 on system, user, tool replies, padding and control prefixes outside generated spans. Supervise assistant call syntax, arguments, text and the intended turn terminator. Document exactly which boundary tokens are targets.
- [ ] Assert one BOS where required and correct EOS/turn markers. Check a literal assistant delimiter inside user text, multiple calls, a final clarification, empty content with a tool call, Unicode and two adjacent packed examples. Compare decoded labeled tokens against expected spans. Ensure packing cannot leak context between examples.
- [ ] Print at least three masked examples per family with ignored tokens shown as underscores. Log five rendered samples per run in a private W&B table. Require a nonzero target-token count on every row. Replay parsed calls from the rendered prompt to validate schema equivalence.

## 4.5 Configure and run SFT

Create matching `configs/train/sft_<model>.yaml` and `configs/jobs/sft_<model>.yaml` for `gemma4_31b`, `ministral3_14b` and `gemma4_e4b`. Use the M0 entrypoint, `temper-train sft`, `--resume` and a unique run ID. Apply cosine schedule, 3% warmup, seed 3407, dropout zero and the seven language projections from M3. Log actual trainable names and dtypes.

| Setting | Gemma 4 31B | Ministral 3 14B Instruct 2512 | Gemma 4 E4B |
| --- | --- | --- | --- |
| Weights | NF4 double-quantized QLoRA | Dequantize FP8 to bf16 for LoRA, freeze vision | bf16 LoRA, keep cache enabled |
| Rank / alpha | 32 / 64 | 32 / 64 | 16 / 32 |
| LR | 8e-5 | 1e-4 | 1e-4 |
| Context | 6,144 | 8,192 | 8,192 |
| Microbatch × accumulation | 2 × 8 | 1 × 16 | 4 × 4 |
| Rows × epochs | 6,000 × 1 | 8,000 × 1 | 8,000 × 2 |
| Expected updates at 16 rows/update | 375 | 500 | 1,000 |
| Optimizer | paged_adamw_8bit, decay 0.01, clip 1.0 | adamw_8bit | adamw_8bit |
| GPU estimate | 6–7 hours | 3–4 hours | 2 hours |

1. Validate the resolved config. For Ministral probe `FineGrainedFP8Config(dequantize=True)` and inspect loaded dtypes. For E4B assert cache stays enabled through wrappers, checkpointing and generation. Generate a known short answer before the first update.
2. Overfit 32 rows with each new script. Check loss approaches zero and calls parse. Run 50 debug updates on 64 examples at 1,024 context. Test resume and compare labels, LR and next row IDs. Then profile real maximum lengths, including backward and optimizer state allocation.
3. Aim for 40–44 GB with 4 GB free. Adjust microbatch and accumulation together to preserve the effective batch. On 31B try 1 × 16 before shortening to 4,096. Test checkpointing, safe packing and paged optimization. Record any quantization, rank or length change as a distinct experiment with recomputed input counts.
4. Track per-update loss, LR, gradient norm, labeled tokens, cumulative rows, peak allocation and throughput. The source anticipates E4B loss around 13–15 and 31B around 1–3 initially. Inspect trends. Stop on nonfinite loss or values around 100 and audit accumulation and masking. Retry instability from the last finite checkpoint with bf16 and a smaller LR after diagnosis.
5. Segment long runs below six hours using M0 recovery. Save milestones by rows consumed, including E4B at 2,000, 4,000 and 8,000 rows (updates 125, 250, 500 under fixed batching), plus the 16,000-row final. Preserve milestone copies beyond rolling retention.
6. Pause training for mid-run and final 100-task dev scoring on the same provider. Use vLLM with the matching base and adapter. If 31B FP8 plus LoRA fails, use the [Plan 06](06-export-and-release.md) bf16 merge and FP8 path early. Stop the eval endpoint before resuming. Log 20 generations per evaluation.

## 4.6 Run ablations and decide what advances

- [ ] Compare E4B checkpoints on the same dev set. Run two additional 4,000-row, one-epoch experiments from the identical base. Use rank 16 with no-call rows removed and rank 64 with the unchanged first 4,000 rows. Keep the rank experiment's alpha/r ratio fixed at 2 and log this choice. Compare against the 4,000-row main checkpoint and disclose any schedule differences, especially cosine decay over different total updates.
- [ ] Predeclare checkpoint selection by dev success@1, breaking ties by no-call accuracy then earlier step. Record final and selected checkpoint IDs. Score each selected SFT model once on the full M1 suite. Use the same precision, parser and decoding as its base. Save paired results, BFCL, When2Call and strict IFEval, with seeds, n and data tag.
- [ ] Require the paired 95% lower bound above zero on **both** test and heldout success@1 per model, and strict IFEval drop ≤2 percentage points. A missed target remains a reported outcome. Diagnose with dev, parser, masks and run metadata. Never tune on heldout or replace a failed result silently.
- [ ] Save `docs/results/m4/` with selection manifests, loss plots, checkpoint matrix, ablations, intervals and resource usage. Transfer each selected adapter with its exact original base, template and data revision. Label any follow-on run with a failed parent gate exploratory.

## 4.7 Implementation sequence and numerical fixtures

### 04A. Lock down the scratch modules before touching a large model

Create `tests/train/scratch/test_lora.py` with a deterministic rank-one fixture. Use a frozen 2 × 2 identity weight, no bias, row input `[2,3]`, `A=[[1,-1]]`, `B=[[2],[1]]` and alpha 2. The low-rank scalar is −1 and the output is `[-2,1]`. For a loss equal to the sum of both outputs, expect A gradient `[[12,18]]`, B gradient `[[-2],[-2]]` and input gradient `[7,-5]`. The merged weight is `[[5,-4],[2,-1]]`. Test initial, merged and restored predictions.

- [ ] Repeat for a batched tensor shaped `[2,3,5]` projected to width 7 with rank 2. Expect 24 trainable low-rank parameters for this projection. Assert shape `[2,3,7]`, unchanged dtype and frozen bias. This catches a transpose that happens to work in the square test.
- [ ] Initialize the PEFT twin by copying detached weights and adapter parameters. Disable dropout and compare both branches before and after one identical optimizer update. Reset gradients between runs. Pin module names in the report so a missed projection cannot disappear from a mean.
- [ ] In `tests/train/scratch/test_gradcheck.py` pass adapter tensors as explicit double-precision arguments. Perturb both matrices with nonzero values. Record gradcheck failures with shape, dtype and the exact scalar objective.

### 04B. Prove alignment, clipping and normalization

Implement a standalone batch fixture with tokens `[BOS,user,A1,A2,tool,A3,EOS,PAD]`. The example's unshifted labels are `[-100,-100,A1,A2,-100,A3,EOS,-100]`. The scored logit positions after the causal shift are 1, 2, 4 and 5. When A1 and A2 belong to a shared DPO prompt, score only positions 4 and 5. Change the ignored-position logits by a large amount and assert unchanged loss. Change the logit predicting A3 and require a change.

For `tests/train/scratch/test_grpo_math.py` bypass advantage estimation in one test and supply known advantages. With epsilon 0.2 and epsilon_high 0.28 the clipped surrogate before negation must match this table.

| Ratio | Advantage | Unclipped | Clipped | Smaller value |
| ---: | ---: | ---: | ---: | ---: |
| 1.50 | +1 | 1.50 | 1.28 | 1.28 |
| 1.50 | −1 | −1.50 | −1.28 | −1.50 |
| 0.60 | +1 | 0.60 | 0.80 | 0.60 |
| 0.60 | −1 | −0.60 | −0.80 | −0.80 |

For a separate normalization test take three valid tokens with surrogate 1 and one token with surrogate −1. The DAPO loss is −0.5. Averaging the two sequence means gives zero and should fail the test. Repeat with the last sequence fully masked. Expect −1. Test a constant group, negative group mean and truncated completion separately with the resolved trainer's reward scaling.

Write `docs/results/m3/parity.json` as a list of fixture, reference version, parameter path, observed maximum absolute error, expected tolerance and status. Fail if any reference comparison is missing, infinite or NaN. Save the two 1,000-row loss traces with the first differing input key, even if both curves look similar.

### 04C. Materialize exact examples and family-specific masks

- [ ] Produce one ordered parent manifest under `data/sft-v1/` with `row_id`, `parent_revision`, `source`, `license`, `domain`, `template`, `policy`, `observed_tags`, `selection_seed` and a map of token counts by tokenizer digest. Store subset memberships by row ID. Keep message payloads in their immutable source shards.
- [ ] Select the constrained cases first, using eligibility for length, source, category and template capacity. Fill remaining source quotas with a deterministic shuffled order. On a shortage print the missing constraint and eligible reserve by source. A replacement must pass dedupe and overlap checks against the final population.
- [ ] Assert the 31B membership set is a subset of the 8,000 parent. Assert the 4,000 main E4B IDs equal the ordered first 4,000 consumed IDs, including sampler shuffling. For the rank experiment verify an exact order digest match. For the no-call experiment list every replacement pair and the resulting policy distribution.
- [ ] Keep two distinct digests for each tokenizer, one for template and special-token configuration and one for vocabulary assets. Store a rendered fixture's unpadded input IDs, mask, decoded assistant spans and canonical calls for every family. Require live collation to match the recorded fixture even with left or right padding.
- [ ] Add `tests/train/data/test_masks.py` covering the same example alone, in a padded batch and after a packed neighbor. Confirm supervised token count and per-example loss stay unchanged under equivalent attention and position settings. Disable packing for that family if isolation cannot be demonstrated.

### 04D. Qualify the trainer on one device

Implement `temper_train/config.py` with validated base revision, adapter settings, effective batch, data order digest, context, optimizer, precision, warmup, total updates and checkpoint schedule. Write the resolved config beside `run.json` before step one. Verify `--resume` reconstructs the same full-run scheduler when the next segment is shorter.

Use `tests/train/test_sft_resume.py` for a small deterministic CPU stand-in. Stop after one optimizer update and again mid-accumulation. Compare next consumed IDs, LR, labeled token count and updated adapter weights against an uninterrupted control. Make a changed template digest fail the restore. Resume the latest complete step when interrupted in accumulation.

| Probe | Capture | Halt and investigate when |
| --- | --- | --- |
| First batch | Decoded target, ignored tokens, loss denominator and trainable parameter inventory | Zero supervised labels, tool replies scored or vision gradients present |
| Overfit | Loss trace, decoded calls and reference actions for 32 rows | Loss falls while the intended calls remain unlearned |
| Debug resume | Next row IDs, LR, scheduler and gradient norm | Any skipped input, duplicate update or changed LR schedule |
| Longest valid sequence | Peak allocated and reserved memory during forward, backward and optimizer update | Allocation fails or less than 4 GB headroom remains |
| Real pilot | Time per update and upload duration after warmup | Projected finish exceeds the segment deadline or job balance |

### 04E. Schedule checkpoints by global progress

The following boundaries assume 16 examples per optimizer update with no row dropping or packing changes. Round the midpoint up to the next whole update. For other batch sizes trigger milestones from cumulative completed rows and record the actual offset.

| Run | Midpoint dev | Final dev | Additional preservation |
| --- | ---: | ---: | --- |
| 31B | 188 | 375 | Pin selected checkpoint and split before the six-hour deadline |
| Ministral 14B | 250 | 500 | Pin the exact SFT parent for sampling and DPO |
| E4B main | 500 | 1,000 | Preserve 125, 250 and 500 for the data-size analysis and the GRPO parent |
| Each E4B ablation | 125 | 250 | Preserve the final 4,000-row comparator |

At every stop record checkpoint revision, cumulative examples, global optimizer update, epoch, scheduler position, next row ID and remaining steps. Let the training job release the GPU before scoring. Confirm selected adapter files are recoverable independently of the rolling last-two policy. A resumed run that has already reached its target should exit cleanly before booking another device.

### 04F. Deliver a reproducible checkpoint decision

Write `docs/results/m4/selection.json` with a record per model containing eligible checkpoints, dev numerators, no-call denominator, tie-break outcome, chosen checkpoint digest, original base and tokenizer revisions, adapter type, data order digest and associated comparison run IDs. Reconstruct the choice from this file with a unit test. Verify test and heldout values are absent from the selection input.

Save the candidate-minus-base paired deltas for each split and strict IFEval change in `docs/results/m4/comparisons.json`. Include an example of a missed gate in the report generator tests. A test gain of 3 points with an interval from −1 to +7 remains inconclusive even if heldout clearly improves. Record gate status separately for all three models.

### Proposed checks

```bash
uv run pytest tests/train/scratch tests/train/data
uv run temper-train mix --config configs/train/sft-v1.yaml
uv run temper-train inspect --config configs/train/sft_gemma4_e4b.yaml
uv run temper-cloud run configs/jobs/sft_gemma4_31b.yaml --provider runpod
uv run temper-cloud run configs/jobs/sft_ministral3_14b.yaml --provider runpod
uv run temper-cloud run configs/jobs/sft_gemma4_e4b.yaml --provider runpod
uv run temper-eval report --stage sft
```

Run cloud commands one at a time, checking completion and budget between them. [Plan 05](05-dpo-and-grpo.md) consumes the Ministral and E4B parents independently. Preserve 31B SFT for release.

## Close the session

- [ ] Reconcile the six step IDs with the evidence in the [Plan 04 handoff](handoffs/04-training-math-and-sft.md). Write measured outcomes separately from targets. Document failures, skipped checks and changed paths.
- [ ] Hand the 31B SFT artifact directly to Plan 06. Plan 05 needs two independent SFT parents, their exact bases and dev trace fixtures. Name any parent that missed a target and distinguish exploratory continuation from an accepted result.
- [ ] Save the handoff with the implementation changes. Verify that its reproduction commands and evidence references work from the repository root. End with a link to that document and the next unfinished action.
