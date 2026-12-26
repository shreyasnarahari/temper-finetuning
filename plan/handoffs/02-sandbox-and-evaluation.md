# Handoff 02 · Sandbox and evaluation

[Execution plan](../02-sandbox-and-evaluation.md) · [Previous handoff](01-foundation-and-cloud.md) · [Next plan](../03-data-engine-and-dataset.md)

**Status — NOT STARTED**

**Last updated, session owner and time zone — pending**

**Next action — begin 02A after the entry checks in the execution plan.**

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
| [Handoff 01](01-foundation-and-cloud.md) | CPU sync and test commands, local provider and verified serving image | Pending |

## Progress and evidence

For every row give the latest result, exact command or test selector, exit status and a durable log or artifact reference. Distinguish fake, local and live checks. For a skipped check record the reason.

| Work item | Result | Command and exit status | Proof or failure detail |
| --- | --- | --- | --- |
| [02A](../02-sandbox-and-evaluation.md#02a-establish-a-reusable-test-harness) · Fixture and canonical record round trips | Pending | — | — |
| [02B](../02-sandbox-and-evaluation.md#02b-implement-the-first-end-to-end-domain) · Seeded ops episode and mutation traces | Pending | — | — |
| [02C](../02-sandbox-and-evaluation.md#02c-populate-a-concrete-120-template-backlog) · Six domain catalogs and golden policies | Pending | — | — |
| [02D](../02-sandbox-and-evaluation.md#02d-make-coverage-and-isolation-measurable) · Coverage, isolation and CPU timing | Pending | — | — |
| [02E](../02-sandbox-and-evaluation.md#02e-freeze-task-identities-and-reproduce-the-statistics) · Frozen task lists and paired metric tests | Pending | — | — |
| [02F](../02-sandbox-and-evaluation.md#02f-prove-baseline-completeness) · Three complete base scorecards | Pending | — | — |

## Artifacts for the next session

The third column contains proposed locations. Fill the last column with the actual paths or immutable remote revisions, checksums and measured values. Keep raw private data, secret values and signed URLs out of this document.

| Item | Record these details | Planned location | Actual evidence |
| --- | --- | --- | --- |
| Sandbox identity | Code and fixture digests, clock origin, schema version, verified replay command | `packages/sandbox/src/temper_sandbox/` | — |
| Coverage | Tools and templates per domain, goldens passed, wrong cases detected, longest tests and total seconds | `docs/results/m1/coverage.json` | — |
| First fixture | Exact ops seed, expected final hash, counterexample and replay test selector | `tests/sandbox/` | — |
| Evaluation freeze | Dev/test/heldout IDs, 100/300/100 counts, seed ranges and each digest | `configs/eval/suites.yaml` | — |
| Overlap input | External IDs, instruction index revision, normalizer, benchmark scorer pins | `configs/eval/` | — |
| Base models | Three run IDs, model/tokenizer/parser revisions, precisions, 4,800 internal attempt keys, external counts | `docs/results/m1/baselines.json` | — |

## Restore and verify

Run `uv run pytest tests/sandbox tests/evalkit --durations=10`. Replay the recorded ops case and run `uv run temper-eval validate-suites --config configs/eval/suites.yaml`. Compare digests to the handoff. Do not regenerate frozen tasks to make a mismatch disappear.

- Last successful command, working directory and expected output — pending
- Last durable state, exact restart command and first expected new result — pending
- Job IDs, provider, status, checkpoints, outstanding charges and cleanup verification — pending
- Actual GPU hours, other charges, remaining budget and estimate to finish — pending

## Decision for the next session

Fake generation needs the replay contract. Real generation needs frozen splits and the instruction index. Model comparisons need completed, version-matched base scorecards. Report missing suites or changed verifier behavior explicitly.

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

> Read `plan/02-sandbox-and-evaluation.md` and `plan/handoffs/02-sandbox-and-evaluation.md`. Verify the last checkpoint and continue the first unfinished step of Plan 02. Update the handoff with measured results, open issues and the next exact action before stopping.

**For Plan 03 after the required checks pass**

> Read `plan/handoffs/02-sandbox-and-evaluation.md` first, then `plan/03-data-engine-and-dataset.md` and its handoff. Verify the prerequisite evidence and implement Plan 03 only. Continue independent work if a prerequisite is blocked. Update the Plan 03 handoff before ending the session.
