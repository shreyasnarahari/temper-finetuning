# Handoff 03 · Data engine and dataset

[Execution plan](../03-data-engine-and-dataset.md) · [Previous handoff](02-sandbox-and-evaluation.md) · [Next plan](../04-training-math-and-sft.md)

**Status — NOT STARTED**

**Last updated, session owner and time zone — pending**

**Next action — begin 03A after the entry checks in the execution plan.**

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
| [Handoff 01](01-foundation-and-cloud.md) | Teacher deployment, private Hub storage and spending limits | Pending |
| [Handoff 02](02-sandbox-and-evaluation.md) | Frozen split hashes, replay fixture and overlap index | Pending |

## Progress and evidence

For every row give the latest result, exact command or test selector, exit status and a durable log or artifact reference. Distinguish fake, local and live checks. For a skipped check record the reason.

| Work item | Result | Command and exit status | Proof or failure detail |
| --- | --- | --- | --- |
| [03A](../03-data-engine-and-dataset.md#03a-pin-one-campaign-before-starting-a-server) · Campaign configuration and frozen inputs | Pending | — | — |
| [03B](../03-data-engine-and-dataset.md#03b-construct-the-smallest-reproducible-graph) · Six-attempt graph and duplicate audit replay | Pending | — | — |
| [03C](../03-data-engine-and-dataset.md#03c-validate-local-persistence-at-every-crash-boundary) · Fault injection and cold restore | Pending | — | — |
| [03D](../03-data-engine-and-dataset.md#03d-test-selection-math-imports-and-provenance) · Quotas, contamination and source accounting | Pending | — | — |
| [03E](../03-data-engine-and-dataset.md#03e-execute-a-measured-pilot-and-the-real-audit) · Teacher pilot, generation and independent audit | Pending | — | — |
| [03F](../03-data-engine-and-dataset.md#03f-seal-a-dataset-another-session-can-load) · Private dataset freeze and clean download | Pending | — | — |

## Artifacts for the next session

The third column contains proposed locations. Fill the last column with the actual paths or immutable remote revisions, checksums and measured values. Keep raw private data, secret values and signed URLs out of this document.

| Item | Record these details | Planned location | Actual evidence |
| --- | --- | --- | --- |
| Campaign | ID, sanitized config digest, teacher revisions, graph thread, next missing key and audit block | `configs/engine/v0.1.yaml` | — |
| Recovery | Local storage location, last consistent snapshot revision, watermarks and fault test results | `docs/results/m2/recovery.json` | — |
| Training data | Private dataset repo, tag, exact commit, shard checksums, accepted count and distinct task count | `data/v0.1/manifest.json` | — |
| Quality | Rejected by reason, duplicates, policy and tag counts, max template share, audit numerator and denominator | `docs/results/m2/` | — |
| Public pools | Clean counts, licenses, quarantines, 1,000 curve IDs, 800/800/1,600 SFT availability and preference supply | `docs/results/m2/eligibility.json` | — |
| Runtime | Teacher throughput, kept per hour, fallback templates and server teardown evidence | `docs/results/compute.csv` | — |

## Restore and verify

Run `uv run pytest tests/engine tests/importers` first. For an interrupted campaign restore the paired SQLite snapshot, verify the watermark and pending audit, then resume the recorded thread. For a frozen campaign run `uv run temper-engine validate --version v0.1` against a clean download without starting a teacher.

- Last successful command, working directory and expected output — pending
- Last durable state, exact restart command and first expected new result — pending
- Job IDs, provider, status, checkpoints, outstanding charges and cleanup verification — pending
- Actual GPU hours, other charges, remaining budget and estimate to finish — pending

## Decision for the next session

M3 arithmetic can start on CPU. Its curve comparison needs the 1,000 vetted rows. Production SFT depends on audited data, clean imports and the M1 baselines. If only a source pool is short, name the exact mix affected and keep the other outputs available.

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

> Read `plan/03-data-engine-and-dataset.md` and `plan/handoffs/03-data-engine-and-dataset.md`. Verify the last checkpoint and continue the first unfinished step of Plan 03. Update the handoff with measured results, open issues and the next exact action before stopping.

**For Plan 04 after the required checks pass**

> Read `plan/handoffs/03-data-engine-and-dataset.md` first, then `plan/04-training-math-and-sft.md` and its handoff. Verify the prerequisite evidence and implement Plan 04 only. Continue independent work if a prerequisite is blocked. Update the Plan 04 handoff before ending the session.
