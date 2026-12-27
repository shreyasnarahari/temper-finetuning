# M4 · SFT evidence

No model has been trained. There is no `sft-v1`, no checkpoint and no score. This is what was checked
before spending money.

| Check | Result | Reproduce |
| --- | --- | --- |
| Prompts of every reply against vLLM 0.36.0 | 1,188 of 1,188 identical for E4B and Ministral. For the 31B, 392 identical and all 1,188 once the empty thoughts of earlier turns are left out | [rendering.json](rendering.json) |
| Labels against Unsloth's response mask | Ministral identical. For Gemma, Unsloth also scores the newline after `<turn\|>`, and on the 31B the empty thought. We score nothing that it does not | same |
| Production loader and trainer on toy models, GTX 1650 | E4B bf16, 31B NF4 and Ministral bf16: a stopped run continues with error 0, and the loss weighs every token equally | [toy-training.json](toy-training.json) |
| Mixture at full size, scripted teacher, real imports | See below | [mix-rehearsal.json](mix-rehearsal.json) |

## v0.1 as configured cannot supply sft-v1

| Behavior | Needed in 8,000 | Eligible with the present quotas | With raised quotas |
| --- | ---: | ---: | ---: |
| Direct answers (`no_call`) | 1,200 | 900 | 1,380 |
| Error recovery | 800 | 600 | 960 |

The campaign in `configs/engine/v0.1.yaml` stops at its minimum shares of 15% and 10%, as the M2 rehearsal
showed. No imported source can fill the gap: When2Call has one direct answer, and nobody can tell whether
a Toucan row recovered from an error. With 23% and 16% in the parent, the mixture, the 31B subset and both
E4B lists meet every minimum. The rehearsal used golden solutions, so it says nothing about a real teacher.

## Not measured

Memory, speed, overfitting, known answers and cache independence on real weights (`temper-train qualify`),
every training run, dev scores, selection and comparisons.
