# M4 · SFT evidence

No model has been trained. There is no `sft-v1`, no checkpoint and no score. This is what was checked
before spending money.

| Check | Result | Reproduce |
| --- | --- | --- |
| Prompts of every reply against vLLM 0.36.0 | 1,308 of 1,308 identical for E4B and Ministral. For the 31B, 512 identical and all 1,308 once the empty thoughts of earlier turns are left out | [rendering.json](rendering.json) |
| Labels against Unsloth's response mask | Ministral identical. For Gemma, Unsloth also scores the newline after `<turn\|>`, and on the 31B the empty thought. We score nothing that it does not | same |
| Production loader and trainer on toy models, GTX 1650 | E4B bf16, 31B NF4 and Ministral bf16: a stopped run continues with error 0, and the loss weighs every token equally | [toy-training.json](toy-training.json) |
| Mixture at full size, scripted teacher, real imports | See below | [mix-rehearsal.json](mix-rehearsal.json) |

The first row compared vLLM's tokenizers, not a running server. M7 found that the server renders Gemma's
system prompt differently by default. [The evidence](../m7/README.md) has the difference and the flag.

## The first v0.1 quotas could not supply the mixture

| Behavior | Needed in 8,000 | Eligible with the first quotas | With the present ones |
| --- | ---: | ---: | ---: |
| Direct answers (`no_call`) | 1,200 | 900 | 1,380 |
| Error recovery | 800 | 600 | 960 |

The campaign stops at its minimum shares, as the M2 rehearsal showed. No imported source can fill the gap:
When2Call has one direct answer, and nobody can tell whether a Toucan row recovered from an error. The
shares in `configs/engine/v0.1.yaml` are therefore 23% and 16% now, instead of 15% and 10%.

- With the present shares and the real xLAM rows, `sft-v1`, the 31B subset and both E4B lists meet every
  minimum. The mixture has 4,800 Temper, 1,600 Toucan, 800 When2Call and 800 xLAM rows.
- It would do so even if no row covered two behaviors, which is the worst case.
- A scripted campaign of 1,200 rows ended with 276 direct answers and 192 recoveries, exactly the new
  minimum. `temper-engine run --config configs/engine/fake.yaml --resume` shows the same for 100 rows.

The rehearsals used golden solutions, so they say nothing about a real teacher. Recoveries may cost it
more attempts than other rows.

## Not measured

Memory, speed, overfitting, known answers and cache independence on real weights (`temper-train qualify`),
every training run, dev scores, selection and comparisons.
