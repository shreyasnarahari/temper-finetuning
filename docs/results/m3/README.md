# M3 · Training math evidence

The CPU part is complete. The SmolLM3 3B curves have not run, because no 48 GB card is available yet.

## Measured on CPU, fp32

| Fixture | Reference | Comparisons | Largest absolute error | Allowed |
| --- | --- | ---: | ---: | ---: |
| LoRA with B = 0, before and after an update | PEFT 0.22.0 | 118 | 0 | 1e-3 |
| LoRA with B ≠ 0, before and after an update | PEFT 0.22.0 | 118 | 0 | 1e-3 |
| DPO, eight pairs, two updates | TRL 1.19.0 | 72 | 9.5e-07 | 1e-3 |
| GRPO, two prompts, four updates in four microbatches | TRL 1.19.0 | 190 | 3.0e-04 | 1e-3 |

[parity.json](parity.json) lists every comparison and the GRPO conventions. Reproduce it in the parity
environment with `temper-train parity`. The [derivation](dpo-derivation.md) goes from the constrained
reward to the DPO loss.

- An error of 0 is real: three deliberately broken adapters are detected in `test_parity.py`.
- **The GRPO error comes from TRL.** In a group with equal rewards, the mean is off by a rounding error,
  and dividing by 1e-4 turns that into advantages of 3e-4. Ours are exactly zero.
- **TRL's DPO collator scores tool results.** M5 must supply its own mask, as the fixture does.
- Finite-difference checks in float64 pass for two LoRA layers, masked DPO and the clipped surrogate.

## Rehearsal of the curves

![Two identical loss curves](curve-rehearsal.svg)

The real 1,000 rows and tokenizer, but an 8 million parameter model with random weights on a GTX 1650.
Largest difference 0 over 125 updates in fp32, and 0 over 40 updates in emulated bf16. This tests the
tool. It is not the M3 result.

## Not measured

SmolLM3 3B in bf16 on a 48 GB card: `configs/jobs/curve_smollm3.yaml`.
