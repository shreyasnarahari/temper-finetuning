# Handoff 06 · Export and release

[Execution plan](../06-export-and-release.md) · [Previous handoff](05-dpo-and-grpo.md) · [Original roadmap](../01-foundation-and-cloud.md)

**Status — NOT STARTED**

**Last updated, session owner and time zone — pending**

**Next action — begin 06A after the entry checks in the execution plan.**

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
| [Handoff 01](01-foundation-and-cloud.md) | Image versions, CPU capacity, recovery and final cost ledger | Pending |
| [Handoff 02](02-sandbox-and-evaluation.md) | Suite hashes, scoring runtime and reference comparisons | Pending |
| [Handoff 03](03-data-engine-and-dataset.md) | Dataset commit, license evidence, calibration eligibility and audit | Pending |
| [Handoff 04](04-training-math-and-sft.md) | 31B SFT and the two parent lineages, base weights and tokenizer digests | Pending |
| [Handoff 05](05-dpo-and-grpo.md) | DPO and GRPO adapter revisions, composition order and missed targets | Pending |

## Progress and evidence

For every row give the latest result, exact command or test selector, exit status and a durable log or artifact reference. Distinguish fake, local and live checks. For a skipped check record the reason.

| Work item | Result | Command and exit status | Proof or failure detail |
| --- | --- | --- | --- |
| [06A](../06-export-and-release.md#06a-build-an-artifact-register-with-unambiguous-parents) · Candidate ancestry and 14 scored artifact IDs | Pending | — | — |
| [06B](../06-export-and-release.md#06b-rehearse-the-merge-without-loading-a-production-model) · Independent merge and clean-load proof | Pending | — | — |
| [06C](../06-export-and-release.md#06c-prove-one-small-export-through-every-runtime) · Quantized derivatives and calibration | Pending | — | — |
| [06D](../06-export-and-release.md#06d-automate-the-template-and-scoring-checks) · Runtime templates, matrix completeness and tolerance | Pending | — | — |
| [06E](../06-export-and-release.md#06e-generate-the-report-from-a-clean-checkout) · Report, cards, source rights and staging | Pending | — | — |
| [06F](../06-export-and-release.md#06f-rehearse-interruption-and-complete-the-final-handoff) · Release verification, cost closeout and maintenance | Pending | — | — |

## Artifacts for the next session

The third column contains proposed locations. Fill the last column with the actual paths or immutable remote revisions, checksums and measured values. Keep raw private data, secret values and signed URLs out of this document.

| Item | Record these details | Planned location | Actual evidence |
| --- | --- | --- | --- |
| Ancestry | Three selected candidates, original bases, composition order and withheld or exploratory revisions | `docs/results/m7/release.json` | — |
| Merge proof | Three loader commands, dtype, model equivalence and peak host RAM | `docs/results/m7/merges/` | — |
| Builds | 14 artifact statuses, converter pins, calibration digests, checksums and runtime probe results | `docs/results/m7/release.json` | — |
| Scoring | 5,600 greedy keys, 28 result rows, 12 tolerance decisions, missed formats and regression traces | `docs/results/m7/exports.csv` | — |
| Report | Eight stage rows, scientific targets reached or missed, total GPU hours and full cost | `docs/results/m7/stages.csv` | — |
| Publication | Model, dataset and write-up URLs, immutable revisions, visibility, withheld files and clean-reader test | `docs/results/m7/release.json` | — |
| Maintenance | Last valid release, rollback instructions, known limitations, affected downstream artifacts and next review | `docs/results/m7/` | — |

## Restore and verify

Run `uv run pytest tests/export tests/evalkit`. Verify staged or published revisions against the release manifest before invoking a build, upload or tag operation. Reproduce a recorded greedy result and the corresponding tolerance decision. Check model card commands in a clean cache.

- Last successful command, working directory and expected output — pending
- Last durable state, exact restart command and first expected new result — pending
- Job IDs, provider, status, checkpoints, outstanding charges and cleanup verification — pending
- Actual GPU hours, other charges, remaining budget and estimate to finish — pending

## Decision for the next session

Distinguish locally built, staged, published and independently downloaded artifacts. List each missing scientific or publication target explicitly. Close out confirmed costs and record a reproducible maintenance action if any follow-up remains.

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

> Read `plan/06-export-and-release.md` and `plan/handoffs/06-export-and-release.md`. Verify the last checkpoint and continue the first unfinished step of Plan 06. Update the handoff with measured results, open issues and the next exact action before stopping.

**For a maintenance session**

> Read `plan/handoffs/06-export-and-release.md` and `plan/06-export-and-release.md`. Verify the published revisions and open issues before working on the recorded maintenance item. Preserve the previous evidence if a new release is needed.
