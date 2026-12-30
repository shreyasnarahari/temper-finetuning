# 0007 · Preference pairs, verifier rewards and their trainers

2026-12-27 · Accepted · Affects M5, M6 and the merge in M7

## Trainers

Importing Unsloth replaces TRL's trainers, so parity with plain TRL does not cover the training image.
`tests/gpu_preferences.py` therefore compares the gradients inside the image with the M3 functions.

| Library behavior | Effect | What we do |
| --- | --- | --- |
| TRL copies a PEFT adapter as `ref` and compares against the copy | The reference is the SFT model, not the base that the plan names | Delete the copy, then check that one adapter with the parent's weights is left |
| TRL's DPO collator scores tool results | The model is trained on text it does not write | Our own mask. Every step checks which tokens were scored |
| TRL's cache of reference scores ignores the mask | Old scores after a change of mask | The cache is off |
| Unsloth replaces the GRPO loss | M3's parity does not apply | The loss and the advantages come from `scratch.grpo_math` |
| AdamW applies decay and momentum to zero gradients | An update without any signal still moves the weights | Such an update drops its gradients and is logged as `skipped` |
| TRL stops at the model's own end tokens | A finished call could count as cut off | The end tokens are set from the pinned family |

- The other two defaults named in ADR 0006 do not matter here: DPO and GRPO do not use the token count
  of the trainer, and hidden NaN losses are off in all stages.
- **DPO: stop on a broken reference, only report displacement.** A panel of 64 pairs is scored every 25
  updates. Three falls of both likelihoods save a checkpoint and set `displaced`. A person decides then.
- **A branch may only change `beta` and the loss terms.** The restored scheduler would silently keep the
  old learning rate, so another rate needs a new run.
- **GRPO samples depend on the weights, the prompts and the update number**, not on what ran before. A
  killed update is sampled again identically, and a stop during a long screening loses nothing. A batch
  serves one update, so old and new policy are the same and clipping never acts. `epsilon` matters only
  if batches are reused one day.
- The GRPO learning rate is constant after 10 updates. A falling one would look like a plateau at 600.

## Pairs

- An attempt that failed for infrastructure reasons is retried, then given up. It is never an answer.
- Order of preference: unneeded calls, near misses, fewer steps, then malformed replies. Two pairs of one
  task have different kinds of failure if possible.
- "Fewer steps" needs both branches to have changed the same state paths.
- A malformed reply is used only if our text equals the raw output and it was not cut off.
- Imported preferences keep the source's direction. `operator` marks those that no rule of ours covers.
  They stay below one third of all pairs, also when the policy yields little.
- The server must repeat a recorded dev episode before anything is sampled. vLLM skips adapter modules
  that it does not know with only a warning, and would then answer as the base model.

## Rewards

**A call makes progress if it brings a required write to its target or reveals a fact the task still
needs.** Needed facts come from the golden plan: what a golden call reveals and a later call or the answer
uses. Other calls that reveal the same fact count too. `DECISIVE` names the fact for answers that are
computed. Templates or seeds without a clear fact are not trained on.

- Every call of a turn must contribute. Otherwise reading everything at once would pay.
- The first version paid for listing services when a flag or an error rate was asked for, and for reading
  old citations when a document was. A survey of generic reads found this before any training. These are
  not cases of reward hacking by a model.
- **Deviation: a call on a `clarify` task costs 0.5 as well.** The plan charges only `no_call` tasks and
  asks for a test of the bias. With its weights, a prohibited call earns 0.4 and a question that misses
  the point earns 0, so the reward would teach calling. The two violations are logged apart.
  `reward.clarify: 0` restores the plan.
- Another weight, predicate or sandbox is another training identity, so runs cannot mix them.

## Curriculum

- Success on practised prompts cannot show learning, because solved prompts leave. `pool_success` can: it
  is the mean over a fresh sample of all prompts at each screening.
- Half of the screened prompts admitted and two passes mean that screening adds about 50% more completions.
  This is an assumption until the pilot measures it.

## Decisions

- Dev decides at step 600. The source plan would have used heldout, which would let it choose.
- `decision.json` cannot be loaded if its status does not follow from its own numbers.
- Both stages train the SFT adapter further. **M7 merges one adapter per model, never SFT plus DPO.**
