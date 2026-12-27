# Export scripts

Scripts, not an installable package. They run from the repository root, in the training image. `serve.py`
runs in the serving image. Decisions: [0008](../../docs/adr/0008-export.md).

| Script | Does |
| --- | --- |
| `build.py` | One job: merge, prove, convert, stage |
| `merge.py` | Folds the last adapter into the original bf16 weights and proves it |
| `to_gguf.py` | bf16 GGUF, then Q8_0 and Q4_K_M with llama.cpp |
| `quantize.py` | FP8 and AWQ with llm-compressor |
| `calibration.py` | Chooses the 128 training rows for AWQ. CPU environment |
| `canonical.py` | Writes the prompts that `temper-eval check-server` expects |
| `serve.py` | Checks a staged build and starts vLLM or llama-server |
| `publish.py` | Stages, tags and uploads builds. Every step can be repeated |
| `register.py` | Writes `docs/results/m7/release.json` and refuses a broken ancestry |
| `cards.py` | Model and dataset cards, with checks |

`artifacts.py`, `settings.py` and `weights.py` are shared. A build is a folder named after its inputs,
with a manifest that is written last. An unfinished folder is therefore never used.
