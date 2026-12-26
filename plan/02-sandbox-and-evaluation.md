# 02 · Build the deterministic sandbox and freeze evaluation

**M1 · Weeks 1–3 · CPU first.** Charge base scoring to the shared 5–6 GPU-hour evaluation allowance. Finish with a sandbox that can distinguish a correct solution from a plausible answer that changed the wrong state.

[Source plan](../project-plan/Temper%20execution%20plan.md) · [Previous — foundation](01-foundation-and-cloud.md) · [Next — data engine](03-data-engine-and-dataset.md)

## Starting or resuming this plan

Read the [incoming handoff](handoffs/01-foundation-and-cloud.md) and check the inputs you will use against the recorded revisions. Open the [Plan 02 handoff](handoffs/02-sandbox-and-evaluation.md) before editing. If work has started, verify its last successful check and continue from the first unfinished step. Use the step IDs 02A–02F below to record progress. Treat all proposed filenames, CLI options and example values as implementation targets until verified.

**Session deliverable.** Update the linked handoff in place after every work session, including partial execution or a blocked run. Record the code revision or uncommitted changes, actual tests, evidence paths, live resources and exact next action. A chat summary alone cannot carry this state into a fresh session.

**Execution order**

Use the numbered sections as design references while working through these six steps. Record a checkpoint after each step and before stopping a paid job.

| Step | Work | Reference sections |
| --- | --- | --- |
| [02A](#02a-establish-a-reusable-test-harness) | Fixture and canonical record round trips | 2.1 |
| [02B](#02b-implement-the-first-end-to-end-domain) | Seeded ops episode and mutation traces | 2.2 |
| [02C](#02c-populate-a-concrete-120-template-backlog) | Six domain catalogs and golden policies | 2.3 |
| [02D](#02d-make-coverage-and-isolation-measurable) | Coverage, isolation and CPU timing | 2.3 |
| [02E](#02e-freeze-task-identities-and-reproduce-the-statistics) | Frozen task lists and paired metric tests | 2.4–2.5 |
| [02F](#02f-prove-baseline-completeness) | Three complete base scorecards | 2.5 |

**Inputs** include the M0 workspace, CPU CI, local provider and qualified serving image. Implement one complete `ops` task before adding domains. Use it as the integration fixture for data generation, training masks, evaluation and GRPO replay.

## 2.1 Define canonical records and invariants

Work in `packages/sandbox/src/temper_sandbox/core/`. Use the source's Pydantic fields and protocol signatures. Add a schema version to serialized envelopes, use factories for mutable defaults and reject unexpected fields at boundaries. Keep raw model text beside parsing diagnostics when a generation cannot be represented losslessly.

| Record | Required behavior | Boundary test |
| --- | --- | --- |
| `ToolSpec` | Unique domain-qualified name, description, JSON Schema from typed arguments, domain and mutation flag | Duplicate registration fails at startup |
| `ToolCall` | Deterministic `call_{step}_{index}`, name and structured arguments | Two calls in one turn get distinct IDs |
| `Message` | System, user, assistant and tool roles, optional content, calls, result linkage and separate thinking | Reject orphan results, duplicate replies and assistant-authored tool results |
| `Task` | `domain/template/seed` ID, split, instruction, call policy, exposed names, optimal and max steps, tags | Reject duplicate IDs, missing tools and impossible step budgets |
| `Verdict` | Success, named checks, violations, step and invalid-call counts | A required failed check cannot coexist with success |
| `Trajectory` | Task, messages, verdict, model, source, license, sandbox hash, engine version and token counts | Round-trip through JSON and Parquet without losing nested arguments |
| `PreferencePair` | Shared prompt plus chosen and rejected continuations, reason, pair and task IDs, source | Add license and parent lineage to storage envelope, reject identical continuations |

- [ ] Implement `rng.py` and `clock.py` with explicit seed and fixed epoch. Derive independent deterministic streams for fixture selection, distracting tools and task text. Avoid process-dependent hashing. Reset the clock, counters, event history and data together.
- [ ] In `state.py` define JSON-safe snapshots with stable key ordering, normalized timestamps and sorted unordered collections. Hash canonical UTF-8 bytes. Store separate digests for backend state and the sandbox code plus fixtures. Test two clean processes and varying dictionary insertion order.
- [ ] In `tool.py` and `registry.py` validate tool allowlists before dispatch. Validate arguments strictly. Return compact structured error JSON for unknown field, missing argument, invalid type, nonexistent entity, disallowed tool and precondition failure. Invalid calls must leave business state unchanged. Surface internal programming failures separately.
- [ ] Track a private event log with before/after hashes, normalized arguments, touched objects, outcome and turn ID. Compare snapshots and history so a write followed by an undo remains visible. The model receives only tool outputs and the exposed schemas.

## 2.2 Implement a complete episode

1. Materialize a fresh `Domain.make_backend(seed)`, capture its initial snapshot and create the system and user messages. Keep reference state, tags, golden answer and policy labels private.
2. Call `await policy.act(messages, tools)` with an isolated view. Require an assistant message. Normalize parser output and assign deterministic call IDs. Record malformed attempts even when no call object can be parsed.
3. Execute calls in declared order. Permit independent reads as a parallel group with stable result order. Define conflict behavior for writes explicitly, using ordered execution as the default. Append one linked tool message per attempted structured call.
4. Count one step per assistant decision including the terminal answer. Also count individual calls for the three-call multi-step quota and invalid-call rates. Derive `optimal_steps` by replaying the golden using the same convention. Test a two-read parallel turn followed by a final answer as two steps and two calls.
5. End on a final answer or clarification, an unrecoverable policy failure or the default 12-step cap. Distinguish infrastructure failures from scored attempts. Mark unfinished call chains at the cap unsuccessful. Never silently supply a final answer.
6. Evaluate `Domain.verify(task, backend, messages)` against required state, permitted effects and answer evidence. A recoverable tool error can be followed by success. Preserve its invalid count. A forbidden mutation is disqualifying even if the target state is reached.
7. Assemble the trajectory with execution metadata supplied by the runner. Hash a canonical tuple of task ID, revision-qualified model ID and sample index for `traj_id`. Use a separate run namespace for experiments. Replay recorded calls against a fresh backend and compare tool results, state hashes and verdict.

### First acceptance fixture

For a seeded deployment, show `checkout` at version 18 with last healthy version 17 and a second service `billing` at 43. Ask for rollback of checkout only and confirmation of its version. A scripted policy lists services, reads deployment history, rolls back the resolved service ID and reports 17. Assert the exact target transition, unchanged billing, exactly one authorized mutation and the answer ID/version. Then run these mutations independently.

| Change | Expected result |
| --- | --- |
| Say “rolled back” without executing | `final_state=false` |
| Roll back both, then restore billing | `no_forbidden_writes=false` |
| Correct state, report version 16 | `answer_mentions_version=false` |
| Add unsupported `severity` field, then correct it | Structured error, unchanged first snapshot, recovery can pass |
| Omit which of two services the user meant | Clarify task passes only on a targeted question with zero calls |
| Ask for an explanation using supplied facts | No-call task requires the expected facts and zero calls |

## 2.3 Expand to six isolated domains

For each directory in `temper_sandbox/domains/` implement `schemas.py`, `backend.py`, `tools.py`, `tasks.py`, `verifier.py`, seed fixtures and `golden.jsonl`. Prefix each suggested tool name with the domain. Replace a suggestion if it duplicates an existing operation. Count only implemented, callable, independently tested tools.

| Domain and fixtures | Ten proposed operations | Positive proof and a near miss |
| --- | --- | --- |
| `ops` · services, deploys, flags, time series | list_services, get_service, get_deploy, list_deploys, rollback_deploy, get_flag, set_flag, query_metric, list_regions, get_health | Match service, version and region. Fail a correct version in the wrong region |
| `triage` · tickets, labels, users, duplicate links | search_tickets, get_ticket, create_ticket, add_label, remove_label, assign, list_agents, merge_duplicates, add_note, set_priority | Check owner, labels, survivor and preserved history. Fail reversed duplicate direction |
| `research` · immutable corpus, fact index, notes | search_corpus, fetch_doc, list_sections, extract_table, lookup_fact, list_sources, save_note, get_note, cite, list_citations | Resolve value and citation to supporting section. Fail a real citation to an unrelated document |
| `incident` · alerts, traces, logs, runbooks, rota | list_alerts, get_alert, grep_logs, get_trace, list_runbooks, run_runbook, get_oncall, page_oncall, acknowledge, add_timeline_entry | Match root cause, severity rule and recipient. Fail excess pages even with correct diagnosis |
| `coding` · virtual paths, files, deterministic test predicates | list_files, read_file, search_code, write_file, apply_patch, run_tests, get_diff, list_tests, get_test_result, revert_file | Evaluate hidden fixture predicates and allowed diff. Fail changing test expectations or another file. Never execute generated programs |
| `pr_review` · hunks, line anchors, CI, verdicts | get_diff, list_changed_files, get_file, get_ci_status, list_comments, comment_line, request_changes, approve, get_review, list_checks | Match verdict, file, changed line and issue. Fail approval with blocking CI. Heldout only |

- [ ] Build at least 20 templates per domain. A starting allocation is 3 single-call, 5 multi-step, 3 parallel, 3 no-call, 2 clarify, 2 recovery and 2 distractor-led. Cross-tag qualifying templates so at least 6 per domain support three or more calls. Include some six-call chains. Keep enough distinct templates per quota to satisfy the 2% cap after excluding `pr_review`.
- [ ] Parameterize entities, alternative phrasing, ambiguity, distractors and error conditions. Vary facts as well as IDs. Make recovery depend on a reproducible stale or missing object. A clarification must name the missing field. A generic question mark is insufficient.
- [ ] Give each template a scripted policy, expected checks, one wrong policy per critical check and a replayable example. Determine correctness by outcomes so alternative valid call sequences pass. Store a canonical call only where there is a unique target for argument scoring.
- [ ] Run Hypothesis over nested argument dictionaries, Unicode, nulls, boundary numbers, wrong domains and missing keys. Test interleaved episodes for state leakage. Time all CPU sandbox tests including goldens, deterministic replay, negative cases and reset checks. Keep runtime below 60 seconds.

## 2.4 Prepare and freeze the evaluation suites

- [ ] In `temper_train/data/splits.py` consume a shared sandbox split function. Reserve disjoint seed ranges per split and order candidates by a stable digest of domain, template and seed. Persist the algorithm version, ranges, selected IDs and complete task payloads. Only `pr_review` may enter heldout and it may appear nowhere else.
- [ ] Construct 100 dev tasks (20 per training domain), 300 test tasks (60 each) and 100 heldout tasks. Stratify by policy, depth, error and parallel behavior. Verify split intersections are empty, check repeated instruction text, and replay every selected golden.
- [ ] Before freezing, probe difficulty on **separate pilot seeds** with all three bases. Inspect ceiling effects and trivial shortcuts. Add harder tasks before selecting final lists. Commit immutable manifests and hashes in `configs/eval/` and record the sandbox revision. No model selection on test or heldout.
- [ ] Pin the full When2Call test, BFCL v4 simple, multiple, parallel, irrelevance and multi-turn base subsets, and full IFEval. Save exact source revisions, subset IDs, scorer versions, instructions and expected counts. Give M2 a read-only evaluation instruction index for overlap detection.
- [ ] Implement minimum real generation support here so M1 baselines can run. Put Gemma and Mistral parsers in `temper_engine/parsers/` and share them with `temper_eval/runner.py`. Capture raw turns, canonical messages and parser errors. Plan 03 extends these fixtures for teacher fan-out.

## 2.5 Make each number reproducible

Build `runner.py`, `metrics.py`, `stats.py`, `bfcl.py`, `ifeval.py` and `report.py` in `packages/evalkit/src/temper_eval/`. Keep task ID, suite hash, exact model/adapter, tokenizer, parser, serving precision, decode mode, seed, attempt, raw generation reference, verdict, steps and token counts per result. Retry transport failures with the same key. Treat a malformed model answer as a scored failure. Block publication on missing attempts.

| Metric | Computation and test |
| --- | --- |
| success@1 | One greedy episode per task. Divide successes by all tasks |
| pass^3 | Run three sampled episodes. Average the per-task AND. Outcomes `110`, `111`, `000` give 1/3 |
| No-call accuracy | Correct direct answer or targeted clarification with no attempted tool use, divided by eligible tasks. Report policy slices separately |
| Call quality | Invalid and invented calls divided by attempted calls. Exact canonical argument matches over eligible golden calls. Print denominators and mark empty slices unavailable |
| Efficiency | Mean steps minus golden steps and generated tokens per task. Show successful-only values alongside all attempts |
| External | Use the pinned benchmark scorers, report BFCL subset composition and IFEval prompt-level strict accuracy |

Use Gemma temperature 1.0, top_p 0.95 and top_k 64 for reliability, Ministral temperature 0.1. Record three fixed seeds and pair them across stages. Keep greedy decoding separate. Score all three base models before training through `temper-cloud serve`. Use bf16 for E4B and Ministral and FP8 for 31B when required by memory. Keep comparisons on matched serving settings.

- [ ] Align candidate and reference by exact task ID, split, protocol and sandbox version. Reject duplicates, missing IDs and mismatched samples. Reduce repeated attempts to one statistic per task before resampling.
- [ ] Compute candidate minus reference per task. Resample task indices with replacement 10,000 times using a recorded seed. Report observed mean and 2.5th and 97.5th percentiles in percentage points. Require lower bound strictly above zero for gains. Report inconclusive intervals as such.
- [ ] Test identical models giving [0, 0], uniform wins giving [100, 100], invariance to row order and a shuffled missing-ID failure. Report n, seeds, dataset tag and suite hash on every table.
- [ ] Reserve dev for selection. If a verifier changes, version it, preserve task instances, replay or rerun every affected model and invalidate mixed-version comparisons. Track any new larger suite separately.

## 2.6 Implementation sequence and fixture catalog

### 02A. Establish a reusable test harness

- [ ] Create `tests/sandbox/conftest.py` with `domain_factory(name)`, `scripted_policy(turns)`, `replay_fixture(path)` and `assert_unchanged(before, after, allowed_paths)`. Make the policy fail loudly on unexpected extra turns. Recreate the domain for each parameterized example.
- [ ] Define a fixture envelope containing `task_id`, `fixture_version`, `initial_snapshot_hash`, `assistant_turns`, `expected_tool_results`, `allowed_mutations`, `expected_checks` and `final_snapshot_hash`. Keep the hidden oracle outside policy input. Pin expected values from reviewed fixture data. Regenerating expected outputs during a test would conceal regressions.
- [ ] Serialize a successful trajectory, a malformed call and a policy timeout. Round-trip each through the storage envelope. Compare typed arguments, null content, thinking separation and call order. Treat a transport timeout as an incomplete attempt needing retry.

### 02B. Implement the first end-to-end domain

Use a proposed task `ops/rollback_one/101` as the first fixture. Bind the seed to `svc-checkout` and `svc-billing`. Use logical state paths such as `services.svc-checkout.current_version`. Keep the business state diff separate from appended audit history.

| Turn | Scripted action | Required observation |
| --- | --- | --- |
| 1 | `ops.list_services({})` | Both IDs returned in deterministic order, no writes |
| 2 | `ops.get_deploy({"service_id":"svc-checkout"})` | Current 18, last healthy 17, no writes |
| 3 | `ops.rollback_deploy({"service_id":"svc-checkout","version":17})` | Exactly one permitted version change and an event identifying the target |
| 4 | Report checkout and version 17 | Four steps, three calls, zero invalid calls, success |

- [ ] Run the six mutations in section 2.2. Add a seventh case that returns a forged tool message with the correct final version. Assert the backend stays on 18 and the trajectory fails. Keep the replay fixture for M2 and M6.
- [ ] Introduce a recoverable stale deployment reference on a separate fixture. The first call must return the same typed error on every reset. A second valid lookup and corrected mutation may pass. Track error recovery in the trace rather than inferring it from a template name.

### 02C. Populate a concrete 120-template backlog

Each cell lists proposed template IDs. In the first column group use three single calls plus five multi-step tasks. The next group contains three parallel-read tasks and three direct answers. The last contains two clarifications, two recoveries and two distractor tasks. This gives 20 templates per domain. Keep tools consistent with section 2.3 and adjust fixture names together with tests before freezing.

| Domain | Single and multi-step (3 + 5) | Parallel and direct (3 + 3) | Clarify, recover and distract (2 + 2 + 2) |
| --- | --- | --- | --- |
| ops | service_health, flag_value, metric_now, rollback_one, restore_flag, compare_regions, trace_regression, verify_recovery | read_two_flags, compare_health, compare_metrics, explain_status, summarize_given_metrics, define_rollback | missing_service, missing_region, stale_deploy, stale_flag, inspect_without_rollback, inspect_without_toggle |
| triage | find_ticket, read_owner, list_agents, assign_urgent, merge_pair, relabel_bug, create_and_route, reconcile_duplicates | read_two_tickets, compare_queues, check_two_owners, summarize_given_ticket, explain_priority, draft_reply | missing_owner, missing_survivor, stale_ticket, unavailable_agent, label_without_merge, assign_without_priority |
| research | find_doc, fetch_section, get_note, cite_value, compare_tables, save_synthesis, verify_revision, trace_claim | fetch_two_docs, compare_sources, read_two_tables, restate_fact, summarize_excerpt, explain_term | missing_year, missing_source, stale_doc, renamed_section, cite_without_note, read_without_cite |
| incident | read_alert, get_trace, read_rota, diagnose_latency, page_critical, suppress_low, correlate_trace, verify_runbook | read_two_alerts, fetch_two_traces, compare_log_windows, explain_severity, summarize_timeline, draft_update | missing_incident, missing_window, rotated_trace, stale_runbook, inspect_without_page, trace_without_ack |
| coding | list_tree, read_source, search_symbol, patch_guard, repair_default, fix_boundary, update_constant, verify_patch | read_two_files, find_two_symbols, read_test_results, explain_snippet, predict_output, summarize_diff | missing_file, missing_expected_value, stale_path, patch_conflict, read_without_write, test_without_revert |
| pr_review | read_diff, read_ci, list_checks, block_broken_ci, comment_on_bug, approve_clean, verify_fix, request_test | read_two_files, compare_two_hunks, inspect_two_checks, explain_hunk, summarize_supplied_ci, draft_comment | missing_pr, missing_line, stale_hunk, moved_file, comment_without_vote, inspect_without_approve |

For every ID add an instruction renderer, seed-dependent facts, policy, distractor set, golden script and named negative test. Cross-tag at least one recovery or distractor per domain with three or more real calls. Include independent reads within appropriate longer sequences. Require a solvability check that the exposed tools suffice for the golden. For no-call tasks include all required facts in the instruction. Do not expose an oracle tool.

### 02D. Make coverage and isolation measurable

Generate `docs/results/m1/coverage.json` from the registered implementations, with one record per domain and template. Store number of seeds tested, observed call counts, golden pass rate, failed mutations, unexpected passes, median elapsed time and registered tool names. Test every tool directly and through an episode where applicable. Flag a declared mutation with no permitted state change and a declared read that writes.

- [ ] Add one negative fixture per required verifier check. Derive mutation coverage as the fraction of deliberately incorrect cases rejected for the expected reason. Catch an unrelated crash accidentally counted as a rejection. If a fixture exercises several checks, keep a minimal counterexample for each.
- [ ] Start the full suite in two separate processes with different `PYTHONHASHSEED` values. Compare sorted business-state hashes and verdicts, excluding elapsed time. Profile the slowest ten tests. Reuse immutable parsed fixtures if necessary while isolating mutable backends.
- [ ] Keep `pr_review` fixtures accessible to evaluation only. Test a deliberately mislabeled `pr_review/train` record at the sampling, ingestion and manifest validation boundaries as each component becomes available.

### 02E. Freeze task identities and reproduce the statistics

Use a documented seed allocation such as train 0–999,999, dev 1,000,000–1,099,999, test 1,100,000–1,199,999, heldout 1,200,000–1,299,999 and a separate pilot range beginning at 1,300,000. Reject out-of-range requests. With 20 templates per domain a balanced first pass selects one dev and three test seeds per training template and five heldout seeds per review template. Check for duplicate text, replenish deterministically and persist final selections.

Store `configs/eval/suites.yaml`, ordered task JSONL files, their byte digests and the external instruction index revision. A suite ID must change if sampling, fixtures or the scoring protocol changes. Preserve the previous version for audit.

Create `tests/evalkit/test_paired.py` with four IDs. Reference outcomes `[1,0,1,0]` and candidate outcomes `[1,1,0,1]` give differences `[0,1,-1,1]` and a mean gain of 25 points. The interval must include zero. Shuffle candidate rows to test the join. Remove one reference row to test rejection. For pass^3 verify all three runs belong to the same task and use distinct seed slots.

### 02F. Prove baseline completeness

For each base require 300 greedy test results, 100 greedy heldout results and 1,200 sampled results on the two suites combined. Reconcile 1,600 unique keys per base, 4,800 across three bases, excluding dev and external work. Persist a compact failure ledger of task ID, attempt, parse status, violated check and raw trace reference. Save exact external benchmark counts separately. Store the three base run IDs in `docs/results/m1/baselines.json` with enough configuration to replay a dev case without starting the whole matrix.

## M1 verification and handoff

```bash
uv run pytest tests/sandbox tests/evalkit --durations=10
uv run temper-eval validate-suites --config configs/eval/suites.yaml
uv run temper-eval run --matrix configs/eval/bases.yaml --resume
uv run temper-eval report --stage base
```

- [ ] Save coverage counts, golden and mutation results, timing and hashes in `docs/results/m1/`. Require six domains, ≥60 tools, ≥120 templates, 100% golden passes and all deliberate violations detected.
- [ ] Archive three complete base scorecards and raw result references. Give [Plan 03](03-data-engine-and-dataset.md) the frozen split manifests, evaluation index, replay API and fake policies. Give [Plan 04](04-training-math-and-sft.md) the baseline run IDs.

## Close the session

- [ ] Reconcile the six step IDs with the evidence in the [Plan 02 handoff](handoffs/02-sandbox-and-evaluation.md). Write measured outcomes separately from targets. Document failures, skipped checks and changed paths.
- [ ] Fake generation needs the replay contract. Real generation needs frozen splits and the instruction index. Model comparisons need completed, version-matched base scorecards. Report missing suites or changed verifier behavior explicitly.
- [ ] Save the handoff with the implementation changes. Verify that its reproduction commands and evidence references work from the repository root. End with a link to that document and the next unfinished action.
