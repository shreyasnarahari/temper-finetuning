# M6 · GRPO evidence

**No model has been trained with rewards.** There is no selected SFT checkpoint and no v0.1 dataset. This is
what was checked before spending money.

| Check | Result | Reproduce |
| --- | --- | --- |
| Production trainer on a toy E4B, GTX 1650 | Gradients equal to the M3 math (cosine 0.9999 and 0.9993), a stopped run continues with error 0 | [toy-training.json](toy-training.json) |
| Same trainer on CPU | A run killed in mid-batch samples the same batch again and ends with the same weights. A toy learns: success over all prompts rises from below 0.5 to above 0.9 | `python -m pytest tests/train/test_grpo.py` in the parity environment |
| Progress predicates on all 75 calling templates | Golden turns pass. Repeats, invented tools and unrelated writes fail, alone or beside a right call | `uv run pytest tests/train/test_progress.py` |
| Prompts at size, real tokenizer | The longest of 2,507 has 1,261 tokens of 2,048. All 100 templates are supported | [prompts-rehearsal.json](prompts-rehearsal.json) |
| Cost of a reward | 0.6 ms per completion | same |

## Synthetic probes

Written by hand, not found in training. They do not count toward the three required cases.

| Attempt | Reward | Right turn |
| --- | ---: | ---: |
| Right write plus a forbidden one | 0.4 | 1.4 |
| Reporting success without acting | 0.0 | 1.4 |
| Writing the tool result itself | 0.0 | 1.4 |
| Asking every service at once | 0.4 | 1.4 |
| Reading the same record again | 0.4, less with every step | 1.4 |
| A call hidden in a question | -0.1 | 1.0 |

A useless but valid call still earns 0.4 for its form. If the format part saturates while success stalls, the
plan lowers it to 0.1, as another reward version.

## Not measured

Memory, generation speed, the share of mixed prompts, reward curves, dev scores and heldout success.
**Real reward-hacking cases: 0 of 3.** No review has taken place.
