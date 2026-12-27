# 0008 · Merge, conversion, serving and release

2026-12-27 · Accepted · Affects M7, both images and every score of an exported build

## Merging

- **We edit the original weight files instead of saving the model through transformers.** Each shard is
  copied and only the adapted tensors are overwritten in place. That needs memory for one tensor, every
  other byte stays the original one, and the result is the same on every machine. Saving through
  transformers would also rewrite Gemma's config and drop unused tensors of E4B.
- The files that a merged model keeps are an allow list. Ministral's repository also has
  `consolidated.safetensors`, the unmerged weights in Mistral's format. vLLM would load those.
- **Two proofs.** Every merged layer must equal the original plus PEFT's own update, rounded once. That
  is exact. The logits of the merged files are then compared with the live adapter in a second process.
  They carry the noise of bf16 arithmetic, so their limit only finds gross faults: right merges of toys
  left up to 0.37 of the adapter's effect, a missing adapter leaves 1.0. A changed reply needs a person.
- The ancestry is read from the checkpoints, not only from the config. A second adapter in one merge, or
  a merge into a merged model, cannot be written down.

## llm-compressor 0.15

| Library behavior | Effect | What we do |
| --- | --- | --- |
| No AWQ mapping for Gemma 4, so Llama's is used | It scales `post_attention_layernorm`, which feeds the residual. Toy logits change by 0.67 before anything is quantized | Our own pairs per layer. A test shows that they change nothing |
| The mapping for Ministral also matches the vision tower | The run stops with an error | Pairs name the language model's layers |
| Calibration runs layer by layer and gives each layer an empty key and value store | E4B's 18 sharing layers fail | Each batch keeps its own store. Replays with trial weights get a copy |
| Gemma's tied output matrix is saved again | 2.8 GB more on the 31B | The copy is removed after it was compared |

FP8 is made from the weight files directly, without loading the model.

## llama-server

Our client asks for raw text with `tool_choice: none`. The defaults of llama-server b13729 then do harm:

| Default | Effect | Flag |
| --- | --- | --- |
| Prompt hints | "Tool calling is disabled for this response" is added to the user's message | `--prompt-hints off` |
| Chat parsing | Calls may be taken out of the text that our parser reads | `--skip-chat-parsing` |
| Special tokens hidden | `[TOOL_CALLS]` and `[ARGS]` disappear once parsing is off | `--special` |
| Key from `LLAMA_API_KEY` | With only `VLLM_API_KEY` set, anybody could use the endpoint | `serve.py` sets both |

- The launcher only knew vLLM's metrics. It would have stopped a busy llama-server as idle after 15
  minutes. It reads both now, and a server without known metrics is never called idle.
- **Ministral's template** adds a default system prompt of 541 tokens with today's date when there is no
  system message. Training never did. Every export carries a template with one more line that empties it.
- `temper-eval check-server` runs before every score. It sends the requests that scoring sends and
  compares prompt tokens, end tokens and markers with `configs/export/prompts/`.
- **Known difference.** Mistral's tokenizer in vLLM keeps text such as `[ARGS]` inside a message as plain
  text. Training and llama.cpp turn it into the control token. The sandbox, the task lists and the 12,000
  imported rows contain no such text.

## vLLM and Gemma

**vLLM's default prompt for Gemma is not the training prompt.** It sees that the template can read lists,
turns every text message into one, and the template prints a space after a system prompt from a list. Every
prompt with a system message gets one token more. This concerned the bases of M1, the teacher of M2 and all
later scores, and llama-server does not do it. `--chat-template-content-format string` turns it off, and a
test requires it in every vLLM job for Gemma. The rendering check of ADR 0006 could not see this, because it
used vLLM's tokenizers and not its server.

## Images and jobs

- The training image installs the `export` group: six more packages, no other version. It also has
  llama.cpp's converter. The serving image has the CUDA build of `llama-server`. Both come from one
  pinned release, and the source is checked by its commit.
- Jobs can ask for disk (`disk_gb`). The 31B needs 260 GB for the merge and its GGUF files.
- A merge costs less than a download of its result, so each job makes its own.
- `gguf.py` of the plan is called `to_gguf.py`, because `gguf` is the module that transformers looks for.

## Scores

- The tolerance counts tasks: `100 × (build − reference) >= −2 × n`. No rounding can decide it.
- A rebuilt artifact has another revision and another result file. Old results stay.
- The SFT row of the 31B is the merged FP8 build, because bf16 does not fit on the card.

## Release

- Staging is private. A tag is set only after a fresh download matched, and is never moved to other
  bytes. No script creates a repository or changes who can see it.
- **Licenses, decided by the owner on 2026-12-27.** The rows of our own teacher are MIT, like the code.
- xLAM's card says "for research purposes only". A public research model fits that, so nothing keeps the
  models private. The cards pass the note on to readers and carry the license `other`, `research-only`.
- xLAM's own rows stay out of our dataset, because the source asks every reader to accept its terms first.
