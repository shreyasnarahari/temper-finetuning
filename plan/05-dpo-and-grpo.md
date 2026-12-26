# 05 · Improve reliability with DPO and test verifier rewards with GRPO

**M5 · Weeks 8–9 · 4–5 GPU hours. M6 · Weeks 9–11 · 10–12 GPU hours.** Schedule one branch at a time. Each starts with a different selected SFT checkpoint. The central questions are whether Ministral succeeds consistently over repeated attempts and whether E4B learns better decisions from sandbox feedback.

[Source plan](../project-plan/Temper%20execution%20plan.md) · [Previous — training and SFT](04-training-math-and-sft.md) · [Next — export](06-export-and-release.md)

## Starting or resuming this plan

Read the [incoming handoff](handoffs/04-training-math-and-sft.md) and check the inputs you will use against the recorded revisions. Open the [Plan 05 handoff](handoffs/05-dpo-and-grpo.md) before editing. If work has started, verify its last successful check and continue from the first unfinished step. Use the step IDs 05A–05F below to record progress. Treat all proposed filenames, CLI options and example values as implementation targets until verified.

**Session deliverable.** Update the linked handoff in place after every work session, including partial execution or a blocked run. Record the code revision or uncommitted changes, actual tests, evidence paths, live resources and exact next action. A chat summary alone cannot carry this state into a fresh session.

**Execution order**

Use the numbered sections as design references while working through these six steps. Record a checkpoint after each step and before stopping a paid job.

| Step | Work | Reference sections |
| --- | --- | --- |
| [05A](#05a-prove-sampling-identity-and-coverage) | Four-slot sampling and parent identity | 5.1 |
| [05B](#05b-test-the-preference-decision-and-mask-with-actual-branches) | Pair decisions, masks and source accounting | 5.2 |
| [05C](#05c-prove-the-reference-and-detect-displacement-before-promotion) | DPO reference, displacement checks and M5 decision | 5.3 |
| [05D](#05d-specify-progress-oracles-before-generating-rewards) | GRPO prefix replay and domain predicates | 5.4–5.5 |
| [05E](#05e-validate-one-complete-grpo-update-and-a-resume) | 64-completion update, curriculum and recovery | 5.6 |
| [05F](#05f-package-independently-reproducible-outcomes) | GRPO outcome and independent candidate lineage | 5.8 |

| Branch | Exact parent | Training signal | Primary comparison |
| --- | --- | --- | --- |
| M5 | Ministral 3 14B SFT | Same-task preference pairs from this policy plus capped When2Call preferences | Heldout pass^3 against Ministral SFT with in-domain success protected |
| M6 | Gemma 4 E4B SFT | One assistant decision per completion from a replayed task prefix | Heldout success@1 against E4B SFT, reward curves and documented failures |

Before starting, verify adapter, base, tokenizer, parser, data, sandbox and suite digests against M4. Reproduce a recorded dev example from each parent. Use the M3 arithmetic fixtures, M0 recovery and M1 scoring protocols unchanged. If a parent checkpoint or verifier changes, invalidate affected samples, cached scores and comparisons.

## 5.1 M5 — collect four attempts per training task

- [ ] Build `configs/jobs/sample_ministral3_14b.yaml` and `temper_train/data/pairs.py`. Freeze a unique list of eligible M2 Temper train tasks, sorted by ID, excluding evaluation collisions and `pr_review`. Deduplicate tasks with several verified trajectories. Record N and expect 4N completed attempts.
- [ ] Serve the selected SFT adapter on its matching base through vLLM with the Mistral tool parser. Sample at **temperature 0.8** for diversity. Keep this separate from greedy scoring and temperature 0.1 reliability sampling. Assign four recorded sampling seeds per task and a stable sample index.
- [ ] Recreate each original tool list, initial state and instruction. Call M1 `run_episode` with a fresh backend for each attempt. Persist messages, verdict, attempted calls, normalized error codes, terminal state hash, token counts and parent revision under `source=policy`.
- [ ] Retry interrupted requests under the same ID. Distinguish failures of the model from missing service responses. A failed request cannot serve as a rejected answer. Keep malformed generations as potential negatives only when their exact assistant output is trainable.
- [ ] Profile the first task block. Report verified success histogram for 0, 1, 2, 3 and 4 successes, mixed-task fraction, invalid-call rate, throughput and cost. Estimate attainable pair yield before generating the rest. Stop serving when the attempt ledger is complete.

## 5.2 Build comparable preference pairs

Use `PreferencePair` with an immutable envelope carrying source, license, both trajectory IDs, verifier version, sampling config and decision rule. Assign a stable pair ID from task, ordered parents and decision point. Verify prefix equality in canonical messages **and** rendered tokens.

1. Group by task and matching initial state. Replay each branch. Extract the longest shared complete-message prefix ending immediately before the first different assistant decision. Keep all shared tool responses in the prefix. Reject dangling tool IDs and prompts that differ in instruction or declarations.
2. For each eligible task enumerate distinct response pairs. Prefer a verified success against a near-miss failure. Among successes prefer fewer steps when required results and allowed side effects agree. Include direct answers or required clarification against an unnecessary call. Label specific no-call violations separately even when they also qualify as success versus failure.
3. Keep the unique directed comparison once. Resolve ties with stable trajectory IDs. Drop equal-quality ties and contradictory orderings. Favor distinct failure modes, cap at two pairs per task and log how many candidates each rule removes.
4. Render each continuation with original tool observations for context. Score only assistant continuation tokens. Exclude shared prompt and tool outputs from both likelihood sums. Require complete divergent decisions and a nonempty label mask on both sides within 4,096 total tokens per branch. Reject oversize pairs before training.
5. Mix up to 2,000 eligible When2Call train preferences into roughly 6,000 pairs total. For a 4,000 on-policy target at two pairs per task at least 2,000 productive tasks are needed. If yield is low, expand eligible train tasks and repeat four-sample collection within budget. Report actual shortfalls and source proportions.
6. Run the M2 text overlap and provenance checks on the full prompt and both branches. Keep teacher failures as a separate diagnostic pool. The primary on-policy comparison requires samples from the selected Ministral parent. Publish a private derivative manifest linked to `v0.1`.

### Pair builder acceptance examples

| Four outcomes for the same task | Accept | Reject |
| --- | --- | --- |
| Success in 3 steps, success in 5, wrong owner, transport error | 3-step success versus wrong owner and versus 5-step success | Any preference involving transport failure |
| Four identical correct outputs | No pairs | Artificial duplicates |
| Correct clarification, guessed ID with call, two unrelated failures | Clarification over unnecessary call, at most one other distinct useful pair | Same comparison relabeled as a second pair |
| Four failures | No success-based pairs | Promoting the least verbose failure |
| Different seed or different system prompt | Separate groups | Combining branches across groups |

## 5.3 Implement the M5 trainer and monitor displacement

Create `temper_train/dpo.py`, `configs/train/dpo_ministral3_14b.yaml` and the corresponding job file. Start the trainable adapter at the SFT weights. As specified in the source, compute reference log probabilities with the adapter **disabled** on the shared frozen base. This reference is the underlying base policy. The performance comparator remains the SFT model.

| Parameter | Initial value |
| --- | --- |
| Precision and trainable modules | M4 bf16 LoRA, language modules only, frozen vision |
| Objective | `loss_type=["sigmoid"]`, beta 0.1 |
| Learning rate and warmup | 5e-6 and 10% of optimizer updates |
| Batch | One pair per device × 32 accumulation, effective 32 |
| Duration | One epoch, about 188 updates at 6,000 pairs including a partial final batch |
| Length | 4,096 per prompt plus continuation combined |

- [ ] Assert the adapter is enabled during every policy pass and restored after reference scoring, even on exceptions. Disable reference gradients. Check reference scores stay unchanged through one update. If caching reference scores, key by full tokens, mask, template and reference digest.
- [ ] Confirm that trainer wrapping does not create a second adapter or reset SFT weights. Compare the first eight pairs to the M3 masked loss. Test swapped preferences and check that one supervised update moves the margin in the expected direction on a controlled batch.
- [ ] Overfit 32 clean pairs, then run a 64-pair, 50-step debug job at context 1,024. Measure a real 4,096-token worst case. If memory exceeds the 44 GB target, try activation checkpointing, reference precomputation or QLoRA after dequantization. Recompute references if representation changes. Document resulting precision differences.
- [ ] Save at step 50, midpoint and final even though the run may end before step 200. Track chosen and rejected log probabilities, token-normalized versions, reward accuracy and margin, pair lengths, gradient norms, VRAM and throughput. Use a fixed diagnostic train slice to distinguish changes in likelihood from changes in batch composition.
- [ ] If chosen and rejected likelihood both decline persistently, validate masks and inspect generated outputs. Branch from the last stable checkpoint with `loss_type=["sigmoid","sft"]` and `loss_weights=[1.0,0.2]`. Record the switch step and new config. If needed, test a smaller LR or beta 0.05 separately within the buffer. If margins are high immediately, inspect whether all negatives are trivial.

### M5 decision

Score 100 dev tasks mid-run and at the end. Freeze the selected checkpoint and run the complete M1 suite once. Report test and heldout pass^3 using the same three seeds as SFT. Use heldout pass^3 as the primary reliability number in line with the source publication table. Require its paired 95% lower bound above zero and test greedy success@1 delta ≥0. Publish both deltas and intervals even on failure. Save the attempt histogram, pair distribution, reference check, loss charts and results under `docs/results/m5/`.

## 5.4 M6 — derive single-decision prompts for E4B

Work in `temper_train/data/`, `grpo.py` and `rewards.py`. Use **path A**. Each completion supplies one next assistant turn. Full episodes remain the measurement unit during evaluation.

- [ ] Select verified Temper training trajectories. Enumerate assistant boundaries before a tool decision, recovery, clarification, direct answer or final answer. Exclude evaluation tasks, public structural imports, incomplete tool exchanges and any prefix with private verifier state.
- [ ] Store `prompt_id`, parent trajectory, task and seed, decision index, canonical prefix, exposed tool specs, expected pre-step state hash, sandbox hash, step budget and reference-step metadata in `grpo_prompts/train/` under a new derivative version. Keep future gold actions and answers outside the rendered input.
- [ ] Render with M4 E4B settings. Cap the complete prompt at 2,048 tokens. Drop overlength prefixes that cannot replay exactly. Count losses by domain and depth. Round-trip a first turn, a turn after two parallel replies and a final answer after an earlier error.
- [ ] For each completion rebuild the backend and replay only the prefix. Validate every trusted result and pre-step hash. Parse exactly one assistant turn, execute its calls against an isolated copy and record the effect. Reject generated tool replies and extra turns. Quarantine mismatched replay as a data error.
- [ ] For intermediate steps define explicit per-template progress predicates from observable effects or required evidence. A useful lookup must fetch a relevant object. A required write must have the correct target and value. Require absence of forbidden changes and check the full call group. Accept alternate valid steps. Exclude ambiguous prefixes until a reliable predicate exists.
- [ ] For terminal responses call the complete M1 verifier on the replayed prefix and answer. For intermediate responses log step success separately from episode success. Never append a golden suffix to rescue the candidate.

## 5.5 Implement and attack-test the reward

Log the five numeric components, raw booleans, call count, step count, failure codes, task type and total separately. Use identical predicates for offline tests and online reward calculation. This proposed interpretation awards call bonuses only for actual calls. Test whether this biases behavior on no-call and clarify prompts.

| Part | Calculation | Boundary test |
| --- | --- | --- |
| Success | +1.0 for the appropriate verified step or terminal outcome | Correct text with wrong state earns zero success |
| Format | +0.2 once for a fully parseable call turn | Multiple calls cannot multiply the bonus |
| Arguments | +0.2 once if all calls are exposed and schema-valid | One invented name or bad argument voids this term |
| Extra steps | −0.05 × max(0, steps through this turn − optimal_steps) | At optimum zero, two steps over −0.10 |
| No-call violation | −0.5 once for any attempted call under `no_call` | Include malformed attempts. Track clarify violations separately |

Expected fixtures include 1.4 for a successful valid call at optimum, 1.0 for a correct direct answer, −0.1 for a syntactically and structurally valid but prohibited no-call action with no step excess, and 0.3 for a valid but ineffective call two steps over budget. Verify component sums, independence from completion order and equal scores on repeated replay.

- [ ] Build adversarial fixtures for a useless repeated lookup, a mixed correct-and-forbidden batch, a fabricated success report, a fake tool response and a call hidden in a clarification. Inspect rankings against valid actions. Use these as tests, separate from discoveries in training.
- [ ] If format saturates while task success stalls, test reducing format to 0.1 or requiring a valid tool name. If repeated reads earn progress, require new relevant evidence. If extra writes slip through, check the entire event log. Version reward changes and rescore the same diagnostic batch before restarting from a safe checkpoint.
- [ ] Distinguish reward-only changes from sandbox verifier changes. The latter require the M1 version bump, data revalidation and rescoring. Keep historical traces and label affected runs.

## 5.6 Run the curriculum and training segments

1. Start from the selected E4B SFT adapter, bf16 LoRA rank 16, alpha 32. Require `use_cache=True`, `fast_inference=False` and `use_vllm=False`. Verify one generation before and after initialization. Freeze the original SFT checkpoint for comparison.
2. Before each epoch sample eight attempts per prompt from the current model. Use verified binary step success for the 10–90% filter. With eight attempts, keep 1–7 successes. Record accepted prompt IDs, rates, policy revision and exclusions. Persist this curriculum across resume. Track zero variance in total reward separately from uniform success.
3. Set 16 completions per prompt, four prompts per effective update, maximum completion 1,024 tokens, temperature and top_p 1.0, LR 5e-6, `loss_type="dapo"`, `scale_rewards="group"`, beta 0, epsilon 0.2 and epsilon_high 0.28. Mask truncated completions. Consider beta 0.02 only in a documented drift experiment with a defined frozen reference.
4. Fit one group at a time if necessary and accumulate four groups. Verify the actual trainer partitions, group IDs, advantage normalization and total token denominator with M3 tests. Never normalize a partial group independently. Log all-masked groups and skip empty updates. Benchmark full-length groups before committing.
5. Debug on 64 examples for 50 updates with a shorter context. Check a controlled 32-prompt sample for learning, zero-reward handling, drift and truncation. Log a rollout throughput estimate including curriculum, generation, replay and backward time. At 800–1,000 updates expect 51,200–64,000 training completions before curriculum samples.
6. Plan two segments of about 400–500 updates each under six hours apiece. If measured throughput is lower, add a bounded resume segment and reforecast cost before launching it. Checkpoint every 100 updates plus step 50, segment boundaries and final. Include curriculum, sampler, RNG and reward version. Test an interrupted group by replaying from the previous complete update.
7. Every 100 updates select 20 random completions with a stored seed for human inspection in a private W&B table. Also inspect high-reward failures separately. Plot true step success, component means, total reward, group variance, clipping, completion length, truncation and dev performance.
8. **Proposed resolution of a source conflict.** Use the fixed 100-task dev suite for the step-600 stop decision. The source also requests heldout-based stopping, which would make heldout influence selection. Compare dev success with the initial SFT score at midpoint and step 600. Stop if neither improves. Keep heldout sealed until the selected checkpoint is fixed. Document the decision and actual stop step.

## 5.7 Implementation sequence and branch-specific restart points

### 05A. Prove sampling identity and coverage

Implement `temper_train/data/policy_samples.py` with a materialized sampling schedule. Store task ID, task digest, parent checkpoint digest, decoding config digest, slot 0–3, seed, status, payload checksum and attempts. Make the primary key the combination of the schedule revision, task and slot. Generate seeds from a stable digest of the master seed, task and slot. Persist them before contacting the server. Keep lineage sufficient to re-score previously generated trajectories with a newer verifier.

- [ ] In `tests/train/test_policy_samples.py` schedule three tasks and four slots each. Mark nine complete, one retryable, one in flight from a stopped handle and one pending. Reconcile the old handle and schedule only those last three slots. Replaying a completed slot must leave the 12-key output unchanged.
- [ ] Reuse one recorded M4 dev trace as a loading test, then exclude that dev ID from the schedule. Compare base, active adapter ID, first rendered prompt, declarations and stop markers. Reject a trace from the adapter-disabled reference.
- [ ] At the end of every sampling batch calculate distinct tasks, completed slot count, retry count, scored success histogram, weighted cost per task and useful pairs per 100 tasks. Reconcile the sum of histogram bins against the number of fully sampled tasks. Keep incomplete tasks outside the primary pair builder until every slot is resolved.

### 05B. Test the preference decision and mask with actual branches

Use a seeded `triage` task requesting the correct owner and a priority label. The common prefix includes the user request, an assistant search, its tool response and the resolved ticket ID. In branch 1 assign the correct owner, set the label and report success. In branch 2 set the label but choose an unrelated owner. In branch 3 repeat a read before the same correct writes. In branch 4 produce a malformed call. Verify all branches independently.

1. Prefer branch 1 to branch 2 for the near miss and branch 1 to branch 3 for efficiency. Use the two-pair cap to exclude the easier syntax failure in this fixture. Test that reordering arrival time does not change pair IDs.
2. For each retained pair cut only at an assistant boundary. If a call and its result are identical on both sides, include them in the shared prefix. Reject any branch beginning with an orphan result. Confirm separate continuations retain their own causal tool responses.
3. Store four token counts per pair, prompt length, chosen scored length, rejected scored length and maximum rendered branch length. Check that the chosen and rejected masks ignore the exact same prefix. Test a boundary at 4,096 tokens and a second example at 4,097.
4. Produce `docs/results/m5/pairs.json` with source counts, parent revision, reason counts, discarded-by-cap count, length exclusions, unique task IDs, selected attempt IDs and ordered pair digest. Assert that each accepted preference satisfies a named deterministic predicate.

### 05C. Prove the reference and detect displacement before promotion

In `tests/train/test_dpo.py` first score the same batch with the adapter disabled twice and verify identical reference outputs in evaluation mode. Enable the SFT adapter and compare against M4. Perform one update, then recompute the disabled reference. Assert that it did not move. Force a reference calculation exception and assert adapter state is restored in cleanup.

- [ ] Log per-example policy and reference chosen/rejected sums, target token counts, normalized sums, reward margin and objective. Test policy log probabilities `(-6,-10)` and reference `(-8,-9)`. Deltas are +2 and −1, so beta 0.1 gives margin 0.3. Compare plain sigmoid loss with M3.
- [ ] Freeze a proposed diagnostic panel of 64 eligible train pairs, balanced across reasons when possible. Evaluate it before the first step and every 25 updates without dropout or weight updates. Track chosen mean per labeled token alongside the unnormalized sum. Three consecutive declines in both chosen and rejected scores trigger inspection. Check the masks and diagnostic inputs before attributing the decline to displacement.
- [ ] If a mixed objective is necessary, pin the branch point, loss weights and exact previous optimizer state. Record which schedule remains and run the same panel before resuming. Compare identical dev rows, branch cost and paired outcomes. Keep both run IDs visible.
- [ ] Before starting E4B work write the M5 decision, selected revision, pending tasks and shutdown evidence into this plan's handoff. If a session ends here, the next one starts at 05D without resampling the Ministral policy.

### 05D. Specify progress oracles before generating rewards

Build a registry keyed by template and decision kind in `temper_train/rewards.py`. Inputs are the trusted task, prefix state and evidence, newly executed events, resulting state and candidate message. Return `passed`, named checks, violations and supporting object IDs. Keep reference facts private. Each predicate must have a positive example, a plausible near miss and an unrelated but schema-valid action.

| Domain | Evidence of new progress | Counterexample to reject |
| --- | --- | --- |
| ops | Read the required deployment or restore the correct version on the right service | Re-read a known version without a state change or touch billing |
| triage | Resolve the requested ticket or assign the permitted owner | Same label on a different ticket |
| research | Retrieve a supporting section or cite the document containing the required fact | Repeat a title or cite an unrelated page |
| incident | Isolate the causal trace or page the right rota under the severity rule | Page on a low-severity incident |
| coding | Read a relevant source location or apply an allowed fix moving the hidden predicates forward | Modify a test expectation or a different file |

For direct and clarify decisions use terminal verifier checks. For a recovery prefix require the new attempt to address the preceding error. Check combined effects for a parallel action. Keep `pr_review` entirely outside this registry's training inputs. Report supported and skipped prefixes by template. A low support rate should lead to predicate work before more GPU time.

### 05E. Validate one complete GRPO update and a resume

Create `tests/train/test_group_update.py` using four group IDs and 16 completions each. Feed deterministic totals from the component tests and distinct valid lengths. Shuffle records before grouping and recover by prompt and slot. Reject duplicate, missing or mismatched slots. Compare the loss and gradients against a single effective-batch calculation.

| Group | Fixture | Required observation |
| --- | --- | --- |
| G0 | Equal total reward for every completion | All advantages zero and finite |
| G1 | Eight successes and eight otherwise identical failures | Correct sign of centered advantage in both halves |
| G2 | One high-scoring outlier and varying lengths | Stable normalized values and a global eligible-token denominator |
| G3 | Responses cut off at the limit | Truncation mask excludes all of this group's tokens from loss |

- [ ] On a pilot step persist prompt IDs, generation seeds, old policy revision, reward breakdown, token counts, clipping flags, effective denominator and gradient norm. Avoid retaining unnecessary raw tensors after the debug test.
- [ ] Interrupt after generating two groups but before the optimizer step. On resume restore the previous complete update and discard or consistently replay the entire unfinished batch from its original policy. Verify no sample combines old log probabilities from one policy with outputs from another.
- [ ] Check the curriculum with screen counts 0, 1, 4, 7 and 8 successes out of eight. Only counts 1, 4 and 7 advance. When every prompt is excluded, stop and report the distribution and parent quality. Never substitute heldout prompts.

### 05F. Package independently reproducible outcomes

Use `docs/results/m5/decision.json` and `docs/results/m6/decision.json`. Give each a parent run, candidate run, selected step, comparison suite digest, qualification status, metric numerators and denominators, bootstrap seed and interval, costs and reason for stopping. Include the adapter composition strategy needed for M7. Keep the M4 31B reference in the handoff even though it receives no update here.

Record every GRPO review under `docs/results/m6/reviews/step-<n>.json` with 20 sampled IDs, reviewer findings and links to private traces. For 800 updates expect eight review batches covering 160 review slots. For 1,000 expect ten and 200. If a checkpoint was revisited after a rollback, include the run ID in the review path. Write one case file per distinct observed failure with failing test selector, corrected predicate, impacted revisions and measured change. A single bug on multiple prompts counts as one case.

## 5.8 Verify outcomes and hand off

```bash
uv run pytest tests/train/test_pairs.py tests/train/test_dpo.py
uv run pytest tests/train/test_rewards.py tests/train/test_grpo.py
uv run temper-train pairs --config configs/train/dpo_ministral3_14b.yaml
uv run temper-cloud run configs/jobs/dpo_ministral3_14b.yaml --provider runpod
uv run temper-cloud run configs/jobs/grpo_e4b.yaml --provider runpod
uv run temper-eval report --stage grpo
```

- [ ] Require rising mean reward over at least 500 updates with corresponding verified progress. Compare early and late windows and a fixed diagnostic prompt panel to expose shifts in curriculum difficulty. Check format does not saturate ahead of success. Report early stops and inconclusive trends.
- [ ] Run the complete frozen suite for the selected GRPO checkpoint. Require heldout success@1 paired 95% lower bound above zero against E4B SFT. Keep test, pass^3, no-call, BFCL and IFEval alongside it.
- [ ] Write up three actual reward-hacking cases with anonymized prompt ID, offending output, component trace, expected behavior, root cause, failing regression test, fix, version and before/after evidence. If fewer are observed, report the gap and separate synthetic probes. Save `docs/results/m6/` and the two independent adapter lineages for [Plan 06](06-export-and-release.md).

**Deferred scope.** Multi-turn path B on Ministral 3 8B is a later experiment. It would require `temper_sandbox/trl_env.py` with per-rollout `TemperEnv`, `reset`, domain method wrappers and verifier `get_reward` through TRL `environment_factory`. Keep its results, compute, and configuration separate. The same applies to 31B DPO and operator-supplied preferences.

## Close the session

- [ ] Reconcile the six step IDs with the evidence in the [Plan 05 handoff](handoffs/05-dpo-and-grpo.md). Write measured outcomes separately from targets. Document failures, skipped checks and changed paths.
- [ ] DPO and GRPO can finish independently. Explicitly label the status of each adapter, including failed improvement targets, missing audits and any superseded verifier version. Plan 06 can stage a complete lineage while another remains blocked.
- [ ] Save the handoff with the implementation changes. Verify that its reproduction commands and evidence references work from the repository root. End with a link to that document and the next unfinished action.
