# Handoff 01 · Foundation and cloud

[Execution plan](../01-foundation-and-cloud.md) · [Next plan](../02-sandbox-and-evaluation.md)

**Status — NOT STARTED**

**Last updated, session owner and time zone — pending**

**Next action — begin 01A after the entry checks in the execution plan.**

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
| [Source design](../../project-plan/Temper%20execution%20plan.md) | Workspace inventory, source assumptions, available tooling and unknown credentials by name only | Pending |

## Progress and evidence

For every row give the latest result, exact command or test selector, exit status and a durable log or artifact reference. Distinguish fake, local and live checks. For a skipped check record the reason.

| Work item | Result | Command and exit status | Proof or failure detail |
| --- | --- | --- | --- |
| [01A](../01-foundation-and-cloud.md#01a-create-a-reproducible-cpu-checkout) · CPU workspace, deterministic CI and import boundaries | Pending | — | — |
| [01B](../01-foundation-and-cloud.md#01b-resolve-a-job-without-side-effects) · Job resolution, cost arithmetic and dry-run payloads | Pending | — | — |
| [01C](../01-foundation-and-cloud.md#01c-exercise-each-provider-lifecycle) · Provider lifecycle and endpoint readiness | Pending | — | — |
| [01D](../01-foundation-and-cloud.md#01d-prove-durable-run-state) · Checkpoint recovery and concurrency faults | Pending | — | — |
| [01E](../01-foundation-and-cloud.md#01e-qualify-images-and-shutdown-behavior) · Image qualification and shutdown proof | Pending | — | — |
| [01F](../01-foundation-and-cloud.md#01f-execute-the-recovery-experiment) · 50-step controls and cross-provider continuity | Pending | — | — |

## Artifacts for the next session

The third column contains proposed locations. Fill the last column with the actual paths or immutable remote revisions, checksums and measured values. Keep raw private data, secret values and signed URLs out of this document.

| Item | Record these details | Planned location | Actual evidence |
| --- | --- | --- | --- |
| CPU and CI | Python, uv, lock digest, sync command, suite URL, timings, skipped tests | `docs/results/m0/cpu.md` | — |
| Images | Train and serve digests, platform, registry pull and probe results | `docs/results/m0/images.json` | — |
| Provider contract | Payload fixture paths, active defaults and dry-run command per provider | `tests/cloud/snapshots/` | — |
| Recovery | Control IDs, interrupted run ID, checkpoint revision, 20 errors and worst step | `docs/results/m0/resume.json` | — |
| Persistent state | Private model and data repo IDs, branch convention, cache policy and secret names only | `configs/cloud.yaml` | — |
| Spending | Observed rates, billable seconds, monthly balance and remote terminal states | `docs/results/compute.csv` | — |

## Restore and verify

Run `uv lock --check` and `uv run pytest tests/test_workspace.py tests/cloud` from the checkout. Confirm the smoke fixture can restore on CPU before invoking a provider. For an interrupted leg, verify the committed manifest and remote terminal state before submitting the same run ID. Never create a second live copy of the interrupted run.

- Last successful command, working directory and expected output — pending
- Last durable state, exact restart command and first expected new result — pending
- Job IDs, provider, status, checkpoints, outstanding charges and cleanup verification — pending
- Actual GPU hours, other charges, remaining budget and estimate to finish — pending

## Decision for the next session

Sandbox coding can proceed with working CPU imports and the local provider. Real model baselines depend on qualified serving images and endpoint readiness. Production training additionally depends on checkpoint recovery. Distinguish these three permissions to proceed in the disposition.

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

> Read `plan/01-foundation-and-cloud.md` and `plan/handoffs/01-foundation-and-cloud.md`. Verify the last checkpoint and continue the first unfinished step of Plan 01. Update the handoff with measured results, open issues and the next exact action before stopping.

**For Plan 02 after the required checks pass**

> Read `plan/handoffs/01-foundation-and-cloud.md` first, then `plan/02-sandbox-and-evaluation.md` and its handoff. Verify the prerequisite evidence and implement Plan 02 only. Continue independent work if a prerequisite is blocked. Update the Plan 02 handoff before ending the session.
