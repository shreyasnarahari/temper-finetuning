# 0005 · Data engine and dataset rules

2026-12-27 · Accepted · Affects M2 and every later plan that reads its data

## The ledger decides, the graph only drives

- `ledger.sqlite` holds proposals, launches, requests, attempts, dispositions, audits and commits.
  Graph state holds names and decisions of the current batch, never trajectories. All totals are read
  from the ledger, so a replayed graph step cannot inflate them.
- Attempts are immutable, enforced by triggers. A new opinion is a new disposition revision.
- A batch commits in one transaction. Startup skips batches that are already committed. A ledger that
  is older than its graph is refused.
- Snapshots copy the graph before the ledger. The other order could lose a batch.

## Differences from the plan

| Plan | Built | Reason |
| --- | --- | --- |
| LangGraph node timeout and error handler | A deadline inside the rollout, no handler | After a handler re-raises, a resumed run silently skips that rollout. `tests/test_engine_stack.py` pins this |
| `SqliteSaver` | `AsyncSqliteSaver` from the same package | Rollouts are async, and the sync saver cannot serve them |
| Rollouts in graph state | Names in graph state | Checkpoints stay small and unpack plain data only |
| Near-identical instruction is a duplicate | It must also make the same calls | Templates repeat their wording. On instructions alone, 400 seeds of `coding/fix_boundary` left 50 rows |
| Dedupe search at 0.85 | Search at 0.6, exact Jaccard decides at 0.85 | The approximate search would miss pairs near the threshold |
| Store code in `temper_train` | `temper_engine.remote`, used by both | One implementation of optimistic commits |

## Selection

A row takes a slot only if the remaining slots still cover every missing behavior, even if no later row
covers two at once. Quotas can therefore always be completed. Behavior is read from the replay.
Template tags only steer proposals.

A batch in which nothing got an answer stops the run. Its tasks are asked again later.

The shares of `no_call` and `error_recovery` in v0.1 are 0.23 and 0.16 since 2026-12-27, not the plan's 0.15
and 0.10. `sft-v1` needs 1,200 and 800 such rows and can only get them from here.

## Critique rules

Broken links, unfinished or empty answers, loops, leaked internal names, raw markup and ungrounded IDs.
An ID is ungrounded when the model used or reported it before anything had shown it. Every golden
solution passes these rules.

## Audits

Reviewers are people. `reviewer: scripted` is refused for a real teacher. A decision is checked, stored
in one normal form and used once. The publication audit keeps its first result. Rejected rows lose their
slot, the quotas are refilled and the new population gets a new sample.

## Public data

- **Toucan's configuration names do not identify the generator.** A row lists the model of every step.
  In the ten files used, Qwen3-32B wrote the question of 14,386 of 113,445 rows (12.7%, and 50% of one
  "OSS" file). Every step is checked, and one prohibited model excludes the row.
- The pinned quality tier is completeness 5 and overall 4.5. The scores come from the authors' LLM judge.
  They filter imports only and never grade a Temper episode.
- When2Call contains almost no direct answers. Its replies are questions, refusals or calls, so refusals
  have their own label.
- xLAM is gated and its card limits it to research. The owner accepted the terms on 2026-12-27, for a
  personal research project. `imports-v2` adds 3,000 of its rows to the unchanged rows of `imports-v1`,
  which stays because the M3 curve is pinned to it. Models trained on xLAM carry the same limit, and M7
  must say so in their cards.
- Imported rows say `verification_scope: structural` and have an empty verdict.
- Rows about pull requests or code review are dropped, because `pr_review` is held out.

## Time

Durations come from the event loop's monotonic clock and are only logged. The deadline can decide
whether an attempt counts as an infrastructure failure, but no ID, row or order depends on time.
