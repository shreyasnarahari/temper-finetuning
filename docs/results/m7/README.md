# M7 · Export and release evidence

**No model has been merged, scored or published.** There is no selected adapter, no v0.1 dataset and no frozen
suite. This is what was checked before spending money.

Toy models with random weights went through the production code, the real converters and the real servers.
They have the three real architectures, tokenizers and templates. They say nothing about quality or size.

| Check | Result | Reproduce |
| --- | --- | --- |
| Merge against PEFT, three architectures | Every adapted tensor is bit for bit what PEFT computes, every other byte is the original | `python -m pytest tests/export` in the parity environment |
| Merged files against the live adapter, in two processes | Residual 0.01 for Ministral, 0.30 and 0.35 for the Gemmas. Without the adapter it is 1.0 | [toy-exports.json](toy-exports.json), `proof` |
| 60 right and 60 doubled merges | At most 0.24 when right, at least 0.45 when doubled | [merge-tolerance.json](merge-tolerance.json) |
| 15 builds, all formats | Every projection has the requested storage, nothing else was quantized | [toy-exports.json](toy-exports.json), `builds` |
| Serving in vLLM 0.36.0 and llama-server b13729 | Ten prompts per model equal token by token, all end tokens stop, all tool-call markers arrive | [toy-exports.json](toy-exports.json), `serving` |
| Negative controls on every server | 9 of 9 requests without their tools found, and the wrong end token | same, `controls` |
| Interrupted release | A lost reply makes no second commit. A tag never moves to other bytes | `uv run pytest tests/export/test_publish.py` |
| AWQ pairs, full precision, nothing quantized | Ours change the logits by at most 0.0001. The library's choice for Gemma changes them by 0.67 | `tests/export/test_real_models.py` |

The Gemma residuals are large because random weights amplify rounding. Larger toys left up to 0.37. Their
status is `investigate`, because their gibberish changes with any rounding. That is what the status is for.

## Found on the way

Each of these would have changed scores or cost a paid run, most of them without an error.

| Finding | Effect | Now |
| --- | --- | --- |
| vLLM turns text into lists for Gemma, and the template then prints a space | One wrong token in every prompt with a system message. Also in M1, M2 and M4 | A flag in every job, and a test |
| llama-server adds "Tool calling is disabled" for our kind of request | Every GGUF score would have collapsed | `--prompt-hints off` |
| llama-server hides `[TOOL_CALLS]` | No Ministral call could be read | `--special` |
| The launcher read only vLLM's metrics | A busy llama-server stopped after 15 minutes | It reads both |
| Ministral's repository has a second copy of the original weights | vLLM would have served the unmerged model | An allow list of files |
| Ministral's template adds 541 tokens with today's date | Another prompt than in training when there is no system message | One more line in the exported template |
| llm-compressor picks Llama's AWQ pairs for Gemma 4 | A damaged model | Our own pairs |
| Its calibration loses E4B's shared keys and values | The run fails. A simple fix gives wrong activations | One store per batch, equal to the full model |
| It saves Gemma's output matrix twice | 2.8 GB more on the 31B | Removed after a comparison |

One difference stays. Mistral's tokenizer keeps a typed `[ARGS]` as text, training and llama.cpp do not. No
sandbox file, task or imported row contains such text.

## Not measured

Every score, the 12 tolerance decisions, sizes, conversion times and memory of real models, FP8 on a card that
supports it, llama-server with several slots, uploads to the Hub, and a reader's first download.
[stages.csv](stages.csv) and [exports.csv](exports.csv) have a reason in every row.
