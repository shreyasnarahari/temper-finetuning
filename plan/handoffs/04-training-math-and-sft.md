# Handoff 04 · Training math and SFT

[Execution plan](../04-training-math-and-sft.md) · [Previous handoff](03-data-engine-and-dataset.md) · [Next plan](../05-dpo-and-grpo.md)

**Status — NOT STARTED**

**Last updated, session owner and time zone — pending**

**Next action — begin 04A after the entry checks in the execution plan.**

This is the working record for this plan. Replace pending fields with observations as work proceeds. Use `IN PROGRESS`, `BLOCKED` or `COMPLETE` for execution status. Record scientific targets separately as met, missed or unmeasured. An unsuccessful experiment can still have a complete reproducible record. A dash means no evidence recorded.

## Checkout and input identity

- Implementation commit or working-tree snapshot, branch and dirty paths — pending
- Incoming evidence inspected, upstream revisions and any mismatch — pending
- Environment restore command, Python, dependency lock and image digests — pending
- Files added or changed, interface changes and decision records — pending

## Verify inherited inputs

Check each dependency before using it. Record the revision you actually loaded, how you checked it and which steps a mismatch affects. Continue work that has no dependency on a missing input.

| Source | Input to verify | Actual identity and check |
| --- | --- | --- |
| [Handoff 01](01-foundation-and-cloud.md) | Training image, recovery trace and active spending limits | Pending |
| [Handoff 02](02-sandbox-and-evaluation.md) | Baseline scorecards, parser revisions and suite hashes | Pending |
| [Handoff 03](03-data-engine-and-dataset.md) | Verified dataset commit, import pools, audit decision and curve sample | Pending |

## Progress and evidence

For every row give the latest result, exact command or test selector, exit status and a durable log or artifact reference. Distinguish fake, local and live checks. For a skipped check record the reason.

| Work item | Result | Command and exit status | Proof or failure detail |
| --- | --- | --- | --- |
| [04A](../04-training-math-and-sft.md#04a-lock-down-the-scratch-modules-before-touching-a-large-model) · Manual LoRA fixture and PEFT gradients | Pending | — | — |
| [04B](../04-training-math-and-sft.md#04b-prove-alignment-clipping-and-normalization) · Masked DPO and GRPO parity, SmolLM3 curves | Pending | — | — |
| [04C](../04-training-math-and-sft.md#04c-materialize-exact-examples-and-family-specific-masks) · Immutable mixtures, subsets and render snapshots | Pending | — | — |
| [04D](../04-training-math-and-sft.md#04d-qualify-the-trainer-on-one-device) · Trainer qualification, memory and restore proof | Pending | — | — |
| [04E](../04-training-math-and-sft.md#04e-schedule-checkpoints-by-global-progress) · Three SFT runs and two E4B ablations | Pending | — | — |
| [04F](../04-training-math-and-sft.md#04f-deliver-a-reproducible-checkpoint-decision) · Dev selection, paired scores and parent transfer | Pending | — | — |

## Artifacts for the next session

The third column contains proposed locations. Fill the last column with the actual paths or immutable remote revisions, checksums and measured values. Keep raw private data, secret values and signed URLs out of this document.

| Item | Record these details | Planned location | Actual evidence |
| --- | --- | --- | --- |
| Math | Worst error by module, gradient checks, trainer versions, derivation and curve artifact paths | `docs/results/m3/parity.json` | — |
| Mix | Parent revision, ordered digests for 8k, 6k and both 4k lists, counts, eligibility changes | `data/sft-v1/` | — |
| Masks | Tokenizer and template digests, special tokens, cache flags and fixture locations | `tests/train/data/` | — |
| 31B SFT | Original bf16 base, QLoRA settings, selected adapter revision, merge and serving requirements | `docs/results/m4/selection.json` | — |
| Ministral SFT | Base revision, dequantization, adapter ID, M5 policy loading command and dev trace | `docs/results/m4/selection.json` | — |
| E4B SFT | Base, adapter ID, 2k/4k/8k revisions, ablations and M6 load settings | `docs/results/m4/selection.json` | — |
| Stage scores | Six success deltas and CIs, three strict IFEval changes, pass^3 baselines and missed targets | `docs/results/m4/comparisons.json` | — |

## Restore and verify

Run `uv run pytest tests/train/scratch tests/train/data tests/train/test_sft_resume.py`. Verify the recorded mix order and selected checkpoint manifests before loading an adapter. For an unfinished run, restore its original global schedule and check the next row and LR before continuing.

- Last successful command, working directory and expected output — pending
- Last durable state, exact restart command and first expected new result — pending
- Job IDs, provider, status, checkpoints, outstanding charges and cleanup verification — pending
- Actual GPU hours, other charges, remaining budget and estimate to finish — pending

## Decision for the next session

Hand the 31B SFT artifact directly to Plan 06. Plan 05 needs two independent SFT parents, their exact bases and dev trace fixtures. Name any parent that missed a target and distinguish exploratory continuation from an accepted result.

- Verified outcomes and missed or unmeasured targets — pending
- Safe work to start now and evidence that supports it — pending
- Blocked work, failing input or command, likely cause and next diagnostic — pending
- Deviations from the plan, affected consumers and any required reruns — pending
- First unfinished step, exact file to open and completion check — pending

## Session history

Append one entry per session. Keep the summary above current and preserve earlier failures and decisions below. Use `N/A` with a reason for genuinely inapplicable fields.

| Date and owner | Revision | Steps attempted | Outcomes and evidence | Next action |
| --- | --- | --- | --- | --- |
| Pending | — | — | — | — |

## Prompt for a fresh session

**If unfinished**

> Read `plan/04-training-math-and-sft.md` and `plan/handoffs/04-training-math-and-sft.md`. Verify the last checkpoint and continue the first unfinished step of Plan 04. Update the handoff with measured results, open issues and the next exact action before stopping.

**For Plan 05 after the required checks pass**

> Read `plan/handoffs/04-training-math-and-sft.md` first, then `plan/05-dpo-and-grpo.md` and its handoff. Verify the prerequisite evidence and implement Plan 05 only. Continue independent work if a prerequisite is blocked. Update the Plan 05 handoff before ending the session.
