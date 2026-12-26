# Handoff 05 · DPO and GRPO

[Execution plan](../05-dpo-and-grpo.md) · [Previous handoff](04-training-math-and-sft.md) · [Next plan](../06-export-and-release.md)

**Status — NOT STARTED**

**Last updated, session owner and time zone — pending**

**Next action — begin 05A after the entry checks in the execution plan.**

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
| [Handoff 01](01-foundation-and-cloud.md) | Image digests, recovery instructions and remaining spend | Pending |
| [Handoff 02](02-sandbox-and-evaluation.md) | Frozen scoring protocol, verifier hash and dev selection rules | Pending |
| [Handoff 03](03-data-engine-and-dataset.md) | Eligible task list, When2Call preference inputs and verified prefixes | Pending |
| [Handoff 04](04-training-math-and-sft.md) | Two SFT parent revisions, reference arithmetic checks and tokenizer settings | Pending |

## Progress and evidence

For every row give the latest result, exact command or test selector, exit status and a durable log or artifact reference. Distinguish fake, local and live checks. For a skipped check record the reason.

| Work item | Result | Command and exit status | Proof or failure detail |
| --- | --- | --- | --- |
| [05A](../05-dpo-and-grpo.md#05a-prove-sampling-identity-and-coverage) · Four-slot sampling and parent identity | Pending | — | — |
| [05B](../05-dpo-and-grpo.md#05b-test-the-preference-decision-and-mask-with-actual-branches) · Pair decisions, masks and source accounting | Pending | — | — |
| [05C](../05-dpo-and-grpo.md#05c-prove-the-reference-and-detect-displacement-before-promotion) · DPO reference, displacement checks and M5 decision | Pending | — | — |
| [05D](../05-dpo-and-grpo.md#05d-specify-progress-oracles-before-generating-rewards) · GRPO prefix replay and domain predicates | Pending | — | — |
| [05E](../05-dpo-and-grpo.md#05e-validate-one-complete-grpo-update-and-a-resume) · 64-completion update, curriculum and recovery | Pending | — | — |
| [05F](../05-dpo-and-grpo.md#05f-package-independently-reproducible-outcomes) · GRPO outcome and independent candidate lineage | Pending | — | — |

## Artifacts for the next session

The third column contains proposed locations. Fill the last column with the actual paths or immutable remote revisions, checksums and measured values. Keep raw private data, secret values and signed URLs out of this document.

| Item | Record these details | Planned location | Actual evidence |
| --- | --- | --- | --- |
| Policy samples | Schedule digest, number of tasks, slot status, retry keys and completed histogram | `docs/results/m5/` | — |
| Pairs | Number by source, unique tasks, parent revision, selected keys and ordered digest | `docs/results/m5/pairs.json` | — |
| M5 outcome | SFT parent, reference choice, adapter, beta, loss, dev choice, pass^3 interval and test delta | `docs/results/m5/decision.json` | — |
| M6 training state | E4B parent, prefix set, curriculum digest, last complete group and next update, reward version | `docs/results/m6/` | — |
| M6 outcome | Checkpoint revision, update count, step-600 decision, reward trend, heldout gain and paired interval | `docs/results/m6/decision.json` | — |
| Reviews | 20-sample review counts, distinct real findings, regression tests, fixes and invalidated results | `docs/results/m6/reviews/` | — |
| Merge inputs | 31B SFT pointer plus two selected candidate revisions, base revisions and adapter composition order | `docs/results/m4/selection.json` | — |

## Restore and verify

Run `uv run pytest tests/train/test_policy_samples.py tests/train/test_pairs.py tests/train/test_dpo.py tests/train/test_rewards.py tests/train/test_group_update.py`. Determine which branch is unfinished before loading a model. Recheck the last complete optimizer boundary and active reward or objective version.

- Last successful command, working directory and expected output — pending
- Last durable state, exact restart command and first expected new result — pending
- Job IDs, provider, status, checkpoints, outstanding charges and cleanup verification — pending
- Actual GPU hours, other charges, remaining budget and estimate to finish — pending

## Decision for the next session

DPO and GRPO can finish independently. Explicitly label the status of each adapter, including failed improvement targets, missing audits and any superseded verifier version. Plan 06 can stage a complete lineage while another remains blocked.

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

> Read `plan/05-dpo-and-grpo.md` and `plan/handoffs/05-dpo-and-grpo.md`. Verify the last checkpoint and continue the first unfinished step of Plan 05. Update the handoff with measured results, open issues and the next exact action before stopping.

**For Plan 06 after the required checks pass**

> Read `plan/handoffs/05-dpo-and-grpo.md` first, then `plan/06-export-and-release.md` and its handoff. Verify the prerequisite evidence and implement Plan 06 only. Continue independent work if a prerequisite is blocked. Update the Plan 06 handoff before ending the session.
