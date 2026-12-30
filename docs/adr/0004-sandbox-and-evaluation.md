# 0004 · Sandbox design and evaluation rules

2026-12-26 · Accepted · Affects M1 and every later plan that builds, trains on or scores tasks

## Worlds, templates and wrong policies

- A seed builds a whole world. A template picks its facts from that world and states the request, the
  golden plan, the allowed writes and the answer rules. `make_backend(seed)` therefore needs nothing
  else, as in the source protocol.
- Every check gets a wrong policy derived from the same declaration. A template cannot compile without
  one, or if its goal is already reached at the start.
- A path with an exact target may only ever be set to that target. An undone mistake still fails.
- The state hash is separate from the event log. Tool results come only from the backend, so a policy
  that writes its own result is stopped.

## Answers

- Facts are graded on an explicit `Answer:` line. Two values must be in the requested order, because a
  check that only looked for both numbers accepted them swapped.
- Confirmations are graded by whole tokens: 17 is not found in 170, `svc-a` not in `svc-a-eu`.
- A clarification must ask for the missing detail by name and make no call.
- `tests/sandbox/test_natural_replies.py` holds hand-written correct replies that must pass.

## Evaluation wording is separate

Dev and test tasks use wording that training tasks never use. The first version shared its phrasings.
A measurement showed that Plan 03's 13-word overlap filter would have dropped all 60 of 60 sampled
training rows in about 20 templates. It now drops none. In-domain scores consequently also measure
paraphrasing, which should be said when they are reported.

## Splits

`pilot` (seeds 1,300,000 to 1,399,999) is added to the source's four splits. Its tasks probe difficulty
before the suites are frozen and are never trained on or reported.

## Wire format

`temper_engine.wire` maps `ops.get_flag` to `ops__get_flag` and `call_1_0` to `c00010000` for both
families. mistral-common rejects dots in names and IDs that are not nine alphanumeric characters.
**Training in M4 must render with the same functions.**

The server returns raw text (`tool_choice: none`, `skip_special_tokens: false`) and Temper parses it.
Without the second option vLLM strips Gemma's call markers and the reply arrives empty.
Internal suites, BFCL and later GRPO then agree on what a malformed call is.

## Suite identity

The suite ID is a digest of the split algorithm, seed ranges, sandbox code, protocol and task files. Any
change gives a new ID, and `validate-suites` fails until every model is scored again.

The suite is **provisional**. The plan requires a difficulty probe with the three base models on pilot
seeds before the lists are frozen.

## Failures that count

A conversation that no longer fits the served context is scored as `malformed_reply`. A retry would end
the same way, and one missing attempt blocks the scorecard. While generating training data it is set
aside instead, because it says nothing about the task.

## Changes to the plan

- Coding tests are predicates over the syntax tree. Equivalent fixes pass and nothing is executed.
- The "roll back both, then restore billing" case uses a feature flag, because rollbacks only go to
  earlier versions and could not restore billing.
- When2Call is pinned to its multiple-choice file. The other test file needs an LLM judge.
- Domain-specific `verifier.py` exists only for `coding`. The other five use the shared verifier.
