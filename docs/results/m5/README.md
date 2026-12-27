# M5 · DPO evidence

**No model has been sampled or trained.** There is no selected SFT checkpoint, no v0.1 dataset and no frozen
suite. This is what was checked before spending money.

| Check | Result | Reproduce |
| --- | --- | --- |
| Production trainer on a toy Ministral, GTX 1650 | One adapter, gradients equal to the M3 math (cosine 0.9999), a stopped run continues with error 0 | [toy-training.json](toy-training.json) |
| Same trainer on CPU | Loss, gradient norm and per-pair scores equal plain logits. Stop, kill and signal continue exactly | `python -m pytest tests/train/test_dpo.py` in the parity environment |
| Serving the pinned adapter with vLLM 0.36.0 | Log-probabilities within 0.0006 of transformers. Adapter and base differ by 0.47 | [serving-check.json](serving-check.json) |
| Pair builder at size, real tokenizer, real When2Call rows | All 3,000 imported pairs fit into 4,096 tokens. The longest branch has 2,100 | [pairs-rehearsal.json](pairs-rehearsal.json) |

- The rehearsal used scripted attempts at 300 tasks. Its yield of 186 pairs per 100 tasks says nothing about
  Ministral. The plan needs about 2,000 tasks with useful pairs.
- The serving check used Hugging Face weights. The job loads Mistral's format, for which only the module names
  were checked. `temper-train sample` refuses to start unless the server repeats a recorded episode.

## Not measured

Success histogram, pair yield, memory at 4,096 tokens, speed, likelihood displacement, dev scores, pass^3 and
the test difference. `pairs.json` and `decision.json` do not exist yet.
