# 0006 · Training math, mixtures and the SFT trainer

2026-12-27 · Accepted · Affects M3, M4 and every later plan that renders, trains on or continues from this

## Rendering follows the server, not the training library

- We render with the pinned official template of each model, not with Unsloth's `gemma-4` and
  `gemma-4-thinking`. The server uses the official ones. `infra/docker/check_rendering.py` compares our
  tokens with vLLM's own tokenizers inside the serving image: 1,188 of 1,188 prompts agree per model.
- **Gemma 31B primer.** With thinking off, its prompt ends in an empty thought channel, but the template
  drops that channel from finished turns. We put it back at the start of each turn, unsupervised. Every
  first reply then has its exact inference prompt. Later replies differ by the channels of earlier turns.
- **Gemma, text beside a call.** The template prints it after the tool results, and closes the turn if
  that message is the last one. We drop such text for Gemma. 2,878 of 6,000 Toucan rows have some.
- **Ministral.** The template would add a default system prompt with today's date. The server's tokenizer
  does not, so we remove it.
- A Gemma call ends with `<|tool_response>`, which is an end token for the model. It is supervised.
- Spans come from rendering each prompt and reply, so a role marker typed by a user cannot open one.
- A row is refused if the served model's parser does not read the target back as the same message.

## The trainer

`trl.SFTTrainer` with our rows, order, collator and checkpoints. Three library defaults would have
damaged a run without an error, and each now has a test:

| Default | Effect | Fix |
| --- | --- | --- |
| Gemma 4 sets `accepts_loss_kwargs = False` | Microbatches are averaged, whatever their token counts | The trainer always counts, and refuses to run without the count |
| `logging_nan_inf_filter = True` | A NaN loss is logged as the average so far | Off. A loss that is not finite, or 100 and more, stops the run before it is saved |
| Unsloth falls back to float16 | Another precision than configured | The inventory refuses float16 |

- **`use_cache` on E4B.** The source plan forbids turning it off. In the locked transformers version the
  shared keys and values do not use the cache: logits and gradients are identical either way, also with
  checkpointing. `temper-train qualify` repeats the comparison on the real weights.
- **Ministral** trains from the BF16 repository that M1 evaluates, so nothing has to be dequantized.
- **Order.** The first epoch is the mixture's own order, later epochs are seeded permutations. An E4B
  run's first 4,000 rows are therefore the `prefix` subset.
- **Packing is off.** Restarted positions alone leak between neighbors (`test_masks.py`).
- Segments end through the entrypoint's signal, so training needs no clock of its own.
- Adapters never cover vision or audio. Ministral's vision tower uses the same seven layer names.
  The 31B has no `v_proj` in 10 layers, and E4B no `k_proj` and `v_proj` in 18.

## Mixtures

- A refusal is not counted as `no_call`. Recovery is unknown for imported rows and never claimed.
- `sft-v1` stays as the plan defines it. `sft-v1-noxlam` is the candidate that can be built. It gives
  xLAM's 800 rows to Toucan.
- Files hold row IDs and digests. The payload stays in the dataset version.
- Building needs the CPU environment. Reading works in the training image.

## Selection

`selection.json` holds dev counts, not shares. It cannot be loaded if its choice does not follow from its
own numbers, and its schema has no place for a test or heldout result.
