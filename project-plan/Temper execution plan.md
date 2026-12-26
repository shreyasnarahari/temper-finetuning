# Temper: execution plan

Dec 13, 2026 · @SN

## What Temper is and what done looks like

Temper trains a small tool-using agent model end to end: a LangGraph data engine generates and code-verifies agent trajectories, then Gemma 4 31B, Gemma 4 E4B and Ministral 3 14B go through SFT, DPO and GRPO on that data, in about 40 to 50 hours on one 48 GB GPU rented from RunPod or Modal, about $45 to $55 on RunPod or $80 to $100 on Modal (my estimate). It is project 1 of the five in [Five AI/ML gap projects](https://claude.ai/artifact/ACNTKfwgZ9ct4e1Us54mfQ), and it closes the training gap: data, losses, training loops, reward design and export.

The rule that shapes the whole project: every trajectory and every reward is graded by code against a deterministic sandbox, never by a model. That keeps your offline, deterministic test style and makes reward hacking visible.

![Diagram: Code, not a model, grades every trajectory and reward (Temper pipeline · sandbox to export)](images/chart-e35fef59cff7f769.png)

+ Sandbox (highlighted) · 6 domains, 60+ tools · code verifiers per domain
+ LangGraph data engine · teacher: 26B A4B in vLLM · Send fan-out, resumable
+ Dataset v0.1 · 6,000+ verified runs · + When2Call, xLAM, Toucan
+ SFT · Gemma 4 31B and E4B · Ministral 3 14B
+ DPO · on-policy pairs · Ministral 3 14B
+ GRPO · Gemma 4 E4B verifier rewards
+ Export · merge, GGUF · AWQ and FP8 builds
+ Temper's own test and held-out sets score every stage
+ Sandbox → LangGraph data engine
+ LangGraph data engine → Dataset v0.1
+ Dataset v0.1 → SFT
+ SFT → DPO
+ DPO → GRPO
+ GRPO → Export
+ SFT → Temper's own test and held-out sets score every stage
+ DPO → Temper's own test and held-out sets score every stage
+ GRPO → Temper's own test and held-out sets score every stage
+ Export → Temper's own test and held-out sets score every stage

The sandbox grades the data engine's output and GRPO's rewards; Watchtower's operator decisions later return as new DPO pairs.

### The three training stages in plain words

SFT, DPO and GRPO are three ways to train a model after pretraining. Temper runs them in this order, and each stage starts from the one before it.

| Stage | How the model learns | What it learns from in Temper | What it adds |
| --- | --- | --- | --- |
| SFT (supervised fine-tuning) | By copying: it sees good examples and learns to produce answers like them | The teacher’s tool-use runs that passed the verifier | The format and the basic skill |
| DPO (direct preference optimization) | From pairs: for the same task, one good and one bad attempt; it makes the good one more likely and the bad one less likely, with no separate reward model | Its own SFT samples, split into verified successes and failures (Ministral 3 14B only) | Better judgment between similar answers |
| GRPO (group relative policy optimization) | By practice: it tries each task 8 to 16 times, code scores every attempt, and attempts above the group’s average are reinforced | Scores from the sandbox’s verifier, with no person or model judging | Strategies better than the examples it copied |

GRPO is also where reward hacking shows up: the model can learn to game the score instead of doing the task, which is why every reward part is logged on its own and completions are read by hand.

### Outcomes and done criteria

| Outcome | How it is measured | Target |
| --- | --- | --- |
| Hand-written LoRA and DPO | Outputs and gradients against PEFT and TRL on the same batch | Match within 1e-3 |
| Verifiable sandbox | Domains, tools, task templates, golden trajectories | 6 domains, 60+ tools, 120+ templates, all goldens pass |
| LangGraph data engine | Verified trajectories, resume test, hand audit | 6,000+ verified, no duplicates after a kill, 90%+ of 200 audited are correct |
| SFT on two families | Held-out domain success vs base, IFEval | Paired 95% CI above zero, IFEval drop of 2 points or less |
| DPO | pass^3 on the same suite | Higher than the SFT model, on Ministral 3 14B |
| GRPO on E4B | Held-out domain success vs E4B SFT, reward curves | CI above zero, 3 reward-hacking cases found and fixed |
| Export | GGUF Q4\_K\_M and AWQ vs full precision on Temper’s own test and held-out sets | Within 2 points; model and dataset cards on the Hub |

### What Temper does not do

- No Qwen models, and no Qwen-generated public data (Toucan's Qwen3 config is skipped).
- No full fine-tuning and no multi-GPU training. Everything is LoRA or QLoRA on one 48 GB GPU, sized so each run fills most of the card.
- No paid API teacher. The teacher is Gemma 4 26B A4B in FP8, served by vLLM on the same kind of 48 GB GPU.
- No code tied to one cloud. RunPod and Modal sit behind one small launcher, so switching is a flag.

### Temper stands on its own

Temper is its own repo with its own sandbox, eval suite and statistics. It does not depend on Plumbline, Plumbline Arena, bare-metal-agent or any of the other gap projects, so you can build and finish it first, while bare-metal-agent is being trimmed.

- **Everything it needs lives here:** data generation, training, evaluation, quantized export and the cloud launcher. Every result in this plan comes from Temper's own code.
- **Optional links later:** once Temper is done, Plumbline Arena could import the sandbox package, Kiln could take the merged models, and Watchtower’s approvals could become DPO pairs. None of that is needed to finish Temper.

### Schedule at about 10 hours a week (my estimate)

| Weeks | Milestones |
| --- | --- |
| 1 | M0 setup |
| 1 to 3 | M1 sandbox |
| 3 to 5 | M2 data engine |
| 5 to 6 | M3 LoRA and DPO by hand |
| 6 to 8 | M4 SFT |
| 8 to 9 | M5 DPO |
| 9 to 11 | M6 GRPO |
| 11 to 12 | M7 export and release |

## Models, datasets, licenses and compute

Every run uses one 48 GB GPU, and each model is picked so its run fills about 35 to 45 GB of it. Two families do the training (Gemma 4 and Ministral 3), so every result also shows how much a model's starting point matters. All weights and kept datasets allow fine-tuning; licenses were read from each card on Dec 13, 2026.

### Models sized for a 48 GB GPU

| Role | Model | Size | How it runs | VRAM used of 48 GB (my estimate unless noted) |
| --- | --- | --- | --- | --- |
| Teacher | Gemma 4 26B A4B | 25.2B total, 3.8B active (MoE) | FP8 in vLLM, 64+ requests at once | about 26 GB weights plus 16 GB KV cache |
| Hard-task teacher (optional) | Gemma 4 31B | 30.7B dense | FP8 in vLLM, only for templates the 26B passes under 30% of the time | about 31 GB weights plus 11 GB KV cache |
| Main SFT target | Gemma 4 31B instruct | 30.7B dense | QLoRA, 6,144 context | 22 GB at Unsloth’s defaults ([Unsloth](https://unsloth.ai/docs/fr/modeles/gemma-4/train)); 32 to 40 GB at batch 2 and 6k context |
| Second family, SFT and DPO | [Ministral 3 14B Instruct 2512](https://huggingface.co/RedHatAI/Ministral-3-14B-Instruct-2512) | 13.5B language model plus 0.4B vision encoder | bf16 LoRA, vision tower frozen | 38 to 44 GB; QLoRA fallback 16 to 20 GB |
| GRPO target | Gemma 4 E4B instruct | 4.5B effective, 8B with embeddings | bf16 LoRA, 16 generations per prompt | 17 GB for the model ([Unsloth](https://unsloth.ai/docs/fr/modeles/gemma-4/train)); 32 to 40 GB during GRPO |
| GRPO path B (stretch goal) | [Ministral 3 8B Instruct 2512](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512) | 8.4B plus 0.4B vision | bf16 LoRA with vLLM generating on the same GPU | 40 to 45 GB |
| From-scratch checks | SmolLM3 3B | 3B | CPU for tests, the cheapest 48 GB pod for the curve | 8 to 10 GB |
| Optional control | Olmo 3 7B Instruct | 7B | bf16 LoRA | 20 to 24 GB |

Gemma 4 E2B is dropped: it would leave most of a 48 GB card idle. E4B takes its place as the GRPO model, and the 26B A4B stays a teacher, since Unsloth puts its LoRA training above 40 GB, too tight to leave room for activations.

Model facts that change the code:

- **Gemma 4 chat templates:** use `gemma-4` for E4B and `gemma-4-thinking` for 26B and 31B, with `enable_thinking=False` unless a run is testing thinking. Keep the same template in training, inference and GGUF ([Unsloth](https://unsloth.ai/docs/fr/modeles/gemma-4/train)).
- **Gemma 4 tool format:** calls render as `<|tool_call>call:NAME{...}<tool_call|>` and results as `<|tool_response>response:NAME{...}<tool_response|>`, with string values wrapped in `<|"|>` ([Google](https://ai.google.dev/gemma/docs/capabilities/text/function-calling-gemma4.md.txt)). Your parser must handle that, not JSON.
- **Never set `use_cache=False` on E4B.** It shares KV state across layers and the output turns to garbage ([Unsloth](https://unsloth.ai/docs/fr/modeles/gemma-4/train)).
- **Ministral 3 Instruct ships in FP8** (8B and 14B). Load with `FineGrainedFP8Config(dequantize=True)` to get bf16 before LoRA. Serve with the `mistral` tool parser and a temperature below 0.1, as the card recommends.
- **Normal SFT loss:** E4B starts at 13 to 15, the 26B and 31B at about 1 to 3, per Unsloth. Losses of 100 or more mean gradient accumulation is wrong.
- **FP8 needs an Ada or newer GPU.** The L40S, L40 and RTX 6000 Ada have it; the RTX A6000 and A40 do not, so on those the teacher runs as AWQ 4-bit instead.

### Datasets

| Dataset | Size | License | Use in Temper | Filter |
| --- | --- | --- | --- | --- |
| Your own trajectories | 6,000+ verified | Yours | Main SFT data, DPO negatives, GRPO prompts | Verifier pass, dedupe, mix quotas |
| [When2Call](https://huggingface.co/datasets/nvidia/When2Call/tree/main/train) (NVIDIA) | `when2call_train_sft.jsonl` 23.9 MB, `when2call_train_pref.jsonl` 17.4 MB | CC BY 4.0 | No-call and clarify behaviour; ready DPO pairs | All rows, capped at 3,000 per split |
| xLAM function-calling 60k (Salesforce) | 60,000 | CC BY 4.0, gated, card says research use | Single-call breadth | Sample 3,000; credit APIGen |
| [Toucan-1.5M](https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M/blob/main/README.md) Kimi-K2 and OSS configs | 518,516 and 457,130 rows | Apache 2.0 | Multi-turn calls against real MCP servers | Kimi-K2 and OSS only; top of `response_quality_assessment`; sample 6,000 |
| BFCL v4, IFEval, Temper’s test and held-out sets | n/a | Eval only | Evaluation | Never trained on |

Toucan's `messages` use Hermes-format tools inside the system prompt, so M2 needs a converter into the canonical schema. Its SFT config is skipped, because the card does not say which model made each row. ToolACE stays dropped, as in the five-project doc.

If Temper's model is ever used commercially, rely on When2Call and Toucan, and treat xLAM as unclear because of its research-only statement.

### 48 GB GPUs on RunPod and Modal

The L40S is the default everywhere, because it is the only 48 GB GPU both providers offer and it supports FP8. Prices were read from each provider’s pricing page on Dec 26, 2026.

| GPU | Architecture | FP8 | RunPod on-demand | Modal | Use in Temper |
| --- | --- | --- | --- | --- | --- |
| L40S | Ada | Yes | $1.09 an hour | $0.000553 a second, about $1.99 an hour | Default for every job |
| RTX 6000 Ada | Ada | Yes | $1.09 an hour | Not offered | RunPod fallback when L40S is scarce |
| L40 | Ada | Yes | $0.82 an hour | Not offered | Cheaper RunPod option, somewhat slower |
| RTX A6000 | Ampere | No | $0.69 an hour | Not offered | Training without FP8, M3 checks |
| A40 | Ampere | No | $0.59 an hour | Not offered | Cheapest; evals and cheap teacher runs, with the teacher in AWQ 4-bit because the A40 has no FP8 |

Sources: [RunPod pricing](https://www.runpod.io/pricing), [Modal pricing](https://modal.com/pricing), [Modal GPU guide](https://modal.com/docs/guide/gpu).

Limits that shape the plan:

- **Modal:** a function runs at most 24 hours (default 5 minutes), and GPU functions can be preempted, then restarted on the same input ([timeouts](https://modal.com/docs/guide/timeouts), [preemption](https://modal.com/docs/guide/preemption)). The Starter plan is $0 a month with $30 of compute credit.
- **RunPod:** on-demand pods bill per second and are not preempted, but a pod that sits idle still bills, so every job stops its own pod when it ends. Network storage costs $0.09 per GB a month.
- **Both:** jobs checkpoint to the Hub every 200 steps and stay under 6 hours per segment, so a preemption or a provider switch loses minutes, not a day.

## Repo layout, modules and pinned versions

Temper is one uv workspace with five packages. Only `temper-cloud` knows that RunPod or Modal exist; every training, serving and eval command is a plain CLI that runs the same way on either provider, inside the same container image, or on your laptop’s CPU in fake-model mode.

```text
temper/
  pyproject.toml            # uv workspace root, ruff, pytest config
  uv.lock
  AGENTS.md                 # repo rules: determinism, no Qwen, data provenance, no provider imports outside cloud/
  packages/
    sandbox/                # temper-sandbox: no GPU deps, self-contained
      src/temper_sandbox/
        core/               # tool.py registry.py state.py episode.py verifier.py rng.py clock.py errors.py
        domains/            # ops/ triage/ research/ pr_review/ incident/ coding/
          <domain>/         # schemas.py tools.py backend.py tasks.py verifier.py golden.jsonl
        trl_env.py          # TemperEnv for TRL environment_factory (M6 path B)
    engine/                 # temper-engine: LangGraph data engine, runs on CPU against a remote teacher
      src/temper_engine/
        graph.py nodes/ llm.py parsers/ store.py importers/ cli.py
    train/                  # temper-train: Unsloth, TRL, PEFT
      src/temper_train/
        scratch/            # lora.py dpo_loss.py grpo_math.py (M3)
        data/               # render.py masking.py mix.py pairs.py splits.py
        sft.py dpo.py grpo.py rewards.py hub_ckpt.py config.py cli.py
    evalkit/                # temper-eval: metrics, stats, adapters
      src/temper_eval/      # runner.py metrics.py stats.py bfcl.py ifeval.py report.py
    cloud/                  # temper-cloud: the only package that imports modal or calls RunPod
      src/temper_cloud/
        spec.py             # JobSpec, ServeSpec, GpuClass (Pydantic)
        providers/
          base.py           # Provider protocol
          runpod.py         # RunPod REST v1: create pod, poll, logs, stop, terminate
          modal_app.py      # Modal App: one generic job function, one vLLM web server
          modal.py          # Provider wrapper around modal_app
          local.py          # subprocess or docker on your machine, CPU, used in CI
        entrypoint.py       # runs inside every container: pull cache, run command, push results, stop itself
        prices.py           # price table for cost estimates, dated
        cli.py              # temper-cloud run|serve|logs|stop|cost|doctor
    export/                 # merge.py gguf.py quantize.py cards.py (GGUF, FP8 and AWQ builds)
  infra/
    docker/train.Dockerfile # CUDA base + uv sync --group train; one image for SFT, DPO, GRPO
    docker/serve.Dockerfile # vLLM image for the teacher and for evals
  configs/
    cloud.yaml              # default provider, GPU class, image tags, Hub repos, budget caps
    jobs/                   # teacher.yaml sft_gemma4_31b.yaml sft_ministral3_14b.yaml dpo_*.yaml grpo_e4b.yaml eval_*.yaml
    train/                  # hyperparameters per run, referenced by jobs/
  tests/                    # cross-package tests, fake-model mode, provider payload snapshots
  docs/adr/                 # one short decision record per real choice
  docs/results/             # tables, curves, reward-hacking write-ups
```

### What each module owns

- **sandbox.core:** the `Tool` base class, schema validation, a seeded RNG and a fake clock, so nothing reads wall time. `episode.py` runs one task against one policy and returns a `Trajectory`.
- **sandbox.domains:** one folder per November agent project. Each backend is an in-memory state machine with `snapshot()` and a stable hash. `pr_review` is the held-out domain.
- **engine:** runs on your laptop or a cheap CPU container and calls the teacher’s OpenAI-compatible URL, so the GPU only serves tokens. One function per LangGraph node, each unit-tested with a fake LLM.
- **train.data.render:** turns canonical messages into each family's chat template and returns the assistant-token mask. Everything family-specific lives here and in `engine.parsers`.
- **train.hub\_ckpt:** pushes adapter, optimizer and RNG state to a private Hub repo branch `run/<run_id>`, and `find_latest()` serves every `--resume`. The Hub is the one store both providers share.
- **cloud.spec and cloud.providers:** turn one `JobSpec` into a RunPod pod request or a Modal function call. The cloud section below covers the design.
- **evalkit.stats:** paired bootstrap and pass^k, written here from scratch.

### Pinned versions (PyPI, checked Dec 13 and Dec 26, 2026)

The training image is pinned to what Unsloth 2026.12.8 accepts. vLLM 0.36.0 pins `torch==2.14.0` and accepts Transformers 5.18, so both images share torch 2.14.0 and Transformers 5.18.0.

| Package | Pin | Newest on PyPI | Why the pin |
| --- | --- | --- | --- |
| unsloth / unsloth-zoo | 2026.12.8 / 2026.12.6 | same as of Dec 13 |  |
| trl | 1.19.0 | 1.20.0 | Unsloth requires 1.19.0 or lower |
| transformers | 5.18.0 | 5.27.1 | Unsloth requires 5.18.0 or lower |
| torch | 2.14.0 | 2.15.0 | Unsloth needs below 2.15; vLLM 0.36.0 needs exactly 2.14.0 |
| datasets | 4.8.5 | 5.2.0 | Unsloth requires below 5.0 |
| vllm | 0.36.0 | same | Teacher, evals, GRPO path B; released Dec 25, 2026 |
| peft | 0.22.0 | same |  |
| accelerate / bitsandbytes | 1.16.0 / 0.51.0 | same |  |
| modal | 1.7.1 | same | Modal SDK; needs Python 3.11 or newer |
| runpod | 2.5.0 | same | Optional; the provider calls RunPod’s REST API with httpx |
| langgraph | 1.3.3 | same | Needs Python 3.11 or newer |
| langgraph-checkpoint-sqlite / langchain-core | 3.2.0 / 1.9.4 | same |  |
| pydantic / typer / rich | 2.14.4 / 0.29.3 / 15.0.0 | same | Your usual stack |
| datasketch | 2.0.0 | same | MinHash dedupe |
| wandb or mlflow | 0.31.3 or 3.18.1 | same | Pick one |
| lm-eval / bfcl-eval | 0.4.13 / 2026.3.23 | same | IFEval and BFCL v4 |
| huggingface-hub | 2.7.0 | same |  |
| pytest / hypothesis | 9.2.0 / 6.173.2 | same |  |

Build both images on Python 3.12 and a CUDA base that matches the torch 2.14.0 wheel, and tag each image with the git commit. Because you control the image, CUDA mismatches between runtimes go away.

## Data schemas and interfaces

All data is stored in one canonical, OpenAI-style message schema and rendered into Gemma's or Mistral's format only at training time. That one decision lets the same 6,000 trajectories train both families and lets public data join through small importers.

### Canonical records (Pydantic, in temper\_sandbox.core)

```python
from typing import Any, Literal
from pydantic import BaseModel, Field

Split = Literal["train", "dev", "test", "heldout"]
CallPolicy = Literal["must_call", "no_call", "clarify"]

class ToolSpec(BaseModel):
    name: str                       # "ops.rollback_deploy", unique across domains
    description: str
    parameters: dict[str, Any]      # JSON Schema, generated from a Pydantic args model
    domain: str
    mutates: bool                   # writes state; verifier checks for unwanted writes

class ToolCall(BaseModel):
    id: str                         # deterministic: f"call_{step}_{index}"
    name: str
    arguments: dict[str, Any]

class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] = []
    tool_call_id: str | None = None # set on role="tool"
    name: str | None = None         # tool name on role="tool"
    thinking: str | None = None     # teacher reasoning, kept apart, trained only in the thinking ablation

class Task(BaseModel):
    task_id: str                    # f"{domain}/{template}/{seed}"
    domain: str
    template: str
    split: Split
    instruction: str
    seed: int
    call_policy: CallPolicy
    tool_names: list[str]           # tools exposed, including distractors
    optimal_steps: int              # length of the golden solution
    max_steps: int = 12
    tags: list[str] = []            # "parallel", "error_recovery", "multi_step", "distractor"

class Verdict(BaseModel):
    success: bool
    checks: dict[str, bool]         # "final_state", "no_forbidden_writes", "answer_mentions_id"
    violations: list[str] = []      # "called_tool_on_no_call_task", "invented_tool"
    steps: int
    invalid_calls: int

class Trajectory(BaseModel):
    traj_id: str                    # sha256 of task_id + model_id + sample_index
    task: Task
    messages: list[Message]
    verdict: Verdict
    model_id: str
    source: Literal["teacher", "policy", "when2call", "xlam", "toucan", "watchtower"]
    license: str                    # carried per row into the dataset card
    sandbox_hash: str               # hash of sandbox code + domain data
    engine_version: str
    tokens_in: int
    tokens_out: int

class PreferencePair(BaseModel):
    pair_id: str
    task_id: str
    prompt: list[Message]           # shared prefix up to the decision point
    chosen: list[Message]
    rejected: list[Message]
    reason: Literal["success_vs_fail", "fewer_steps", "no_call", "valid_args", "operator"]
    source: str
```

### Sandbox interfaces

```python
class Backend(Protocol):
    def reset(self, seed: int) -> None: ...
    def snapshot(self) -> dict[str, Any]: ...      # sorted, JSON-safe, hashed by the verifier

class Domain(Protocol):
    name: str
    def tools(self) -> list[ToolSpec]: ...
    def make_backend(self, seed: int) -> Backend: ...
    def sample_tasks(self, rng: Random, n: int, split: Split) -> list[Task]: ...
    def execute(self, backend: Backend, call: ToolCall) -> str: ...  # JSON string or structured error
    def verify(self, task: Task, backend: Backend, messages: list[Message]) -> Verdict: ...

class Policy(Protocol):
    async def act(self, messages: list[Message], tools: list[ToolSpec]) -> Message: ...

async def run_episode(task: Task, domain: Domain, policy: Policy) -> Trajectory: ...
```

Bad arguments never raise. `execute` returns an error string such as `{"error": "unknown_field", "field": "severity"}`, because recovering from errors is a skill the data must teach.

### LangGraph state (temper\_engine.graph)

```python
class EngineState(TypedDict):
    batch_id: str
    tasks: list[Task]
    rollouts: Annotated[list[Trajectory], operator.add]   # reducer merges Send results
    kept: Annotated[list[str], operator.add]              # traj_ids that passed every gate
    stats: Annotated[dict[str, int], merge_counts]

class RolloutInput(TypedDict):                            # payload of each Send
    task: Task
    sample_index: int
    temperature: float
```

Graph: `propose_tasks` → `Send("rollout", ...)` per task and sample → `verify` → `critique` (rule-based quality checks) → `dedupe` → `quota_gate` → `audit` (every 500 kept, `interrupt()` shows you 20 random samples) → `persist`. A conditional edge loops back to `propose_tasks` until the quota table is full.

### TRL bridge for multi-turn GRPO

TRL 1.19's `GRPOTrainer` accepts `environment_factory`: one instance per rollout, public methods become tools, `reset()` starts an episode and an optional `get_reward()` scores it from internal state. `TemperEnv` builds one subclass per domain whose methods wrap `Domain.execute`, and `get_reward()` returns the verifier's success.

### On disk and on the Hub

- `data/<dataset_version>/<kind>/<split>/part-00000.parquet`, where kind is `traj`, `pairs` or `grpo_prompts`.
- `manifest.json` per version: counts per quota cell, sandbox hash, engine git commit, teacher GGUF hash, source mix.
- Pushed to a private Hub dataset repo, one tag per version (`v0.1`, `v0.2`). Every training run logs the dataset tag and the git commit.

### Cloud job spec (temper\_cloud.spec)

One YAML file describes a job in provider-neutral terms; each provider translates it. Nothing in a job file names RunPod or Modal.

```python
GpuClass = Literal["48gb-ada", "48gb-any"]   # ada = FP8-capable; any adds Ampere cards
ProviderName = Literal["runpod", "modal", "local"]

class JobSpec(BaseModel):
    name: str                       # "sft-gemma4-31b-r32"
    kind: Literal["batch", "serve"]
    image: Literal["train", "serve"]
    command: list[str]              # ["temper-train", "sft", "--config", "configs/train/sft_gemma4_31b.yaml", "--resume"]
    gpu: GpuClass = "48gb-ada"
    max_hours: float = 6.0          # hard stop; the run resumes from the Hub next time
    max_cost_usd: float | None = 15.0
    env: dict[str, str] = {}        # non-secret settings only
    secrets: list[str] = ["HF_TOKEN", "WANDB_API_KEY"]
    cache_dir: str = "/cache"       # HF_HOME lives here; a provider volume backs it
    port: int | None = None         # set for kind="serve" (vLLM uses 8000)
    idle_minutes: int = 15          # serve jobs stop after this long with no requests

class Endpoint(BaseModel):          # what temper-cloud serve returns
    provider: ProviderName
    base_url: str                   # OpenAI-compatible, e.g. https://<pod-id>-8000.proxy.runpod.net/v1
    model: str
    handle: str                     # pod ID or Modal function call ID, for stop and logs

class Provider(Protocol):
    def submit(self, job: JobSpec) -> str: ...            # returns a handle
    def serve(self, job: JobSpec) -> Endpoint: ...
    def status(self, handle: str) -> Literal["queued", "running", "done", "failed", "stopped"]: ...
    def logs(self, handle: str, follow: bool = False) -> Iterator[str]: ...
    def stop(self, handle: str) -> None: ...
```

The engine and evals read only `TEMPER_LLM_BASE_URL` and `TEMPER_LLM_MODEL`, so a teacher on RunPod and a teacher on Modal look the same to them.

## Milestones, tasks and done criteria

Eight milestones, each ending in something you can test. Do them in order: M3 can run alongside M2 because it only needs SmolLM3, a CPU and the cheapest 48 GB pod.

### M0: setup and the cloud launcher (week 1)

- [ ] Create the uv workspace with the five packages, ruff, pytest and a GitHub Actions job that runs CPU tests only.
- [ ] Write AGENTS.md: determinism rules, no Qwen models or Qwen-made data, every row carries `source` and `license`, and no `modal` or RunPod import outside `packages/cloud`.
- [ ] Create two private Hub repos: `temper-ckpt` (model) and `temper-data` (dataset), plus accounts on RunPod and Modal with the same secret names (`HF_TOKEN`, `WANDB_API_KEY`) in each.
- [ ] Build `train` and `serve` images from the lock and push them to a private registry, tagged with the git commit.
- [ ] Write `temper-cloud` with the local, RunPod and Modal providers and `entrypoint.py`, as the cloud section describes.
- [ ] Write `hub_ckpt.py` and run the same 50-step LoRA smoke job on both providers: stop it at step 30 on one provider, then resume it on the other.

**Done when:** `uv run pytest` is green on CPU in CI, provider payload snapshot tests pass, the smoke job runs on RunPod and on Modal with one flag changed, and the cross-provider resume reproduces the uninterrupted loss at steps 31 to 50 within 1e-4.

### M1: sandbox (weeks 1 to 3)

Six domains, one per November agent project, at least 10 tools each:

| Domain | Example tools | Verifier checks |
| --- | --- | --- |
| ops | list\_services, get\_deploy, rollback\_deploy, set\_flag, query\_metric | Right service rolled back, no other deploy touched |
| triage | search\_tickets, create\_ticket, add\_label, assign, merge\_duplicates | Labels and owner set, duplicates merged, nothing deleted |
| research | search\_corpus, fetch\_doc, extract\_table, save\_note, cite | Answer cites the doc that holds the fact |
| incident | list\_alerts, grep\_logs, get\_trace, run\_runbook, page\_oncall | Root cause named, page sent only when severity calls for it |
| coding | read\_file, write\_file, run\_tests, apply\_patch, search\_code | Fake test runner passes, no unrelated files changed |
| pr\_review (held out) | get\_diff, get\_ci\_status, comment\_line, request\_changes, approve | Correct verdict, comment on the right line |

- [ ] Build `core`: Tool base class from a Pydantic args model, registry, seeded RNG, fake clock, structured errors, `snapshot()` hashing.
- [ ] Build each domain's backend as an in-memory state machine seeded from small fixture files (fake services, tickets, docs, repos).
- [ ] Write 20+ task templates per domain across these types: single call, multi-step (3+ calls), parallel calls, no-call (answer directly), clarify (a required argument is missing), error recovery (first call fails), and distractor tools.
- [ ] Write a golden solution per template as a scripted policy, and the verifier per domain.
- [ ] Add `split` assignment by hashing `template` and `seed`, so train, dev and test never share an instance, and the test and held-out sets get their own seed ranges.

Tests: every golden passes; property tests with hypothesis that random argument dicts never crash a backend; the same seed gives the same snapshot hash on two runs; a deliberately wrong trajectory fails each verifier.

**Done when:** 6 domains, 60+ tools, 120+ templates, all goldens pass, and the CPU suite runs in under 60 seconds.

### M2: LangGraph data engine (weeks 3 to 5)

- [ ] Start the teacher with `temper-cloud serve configs/jobs/teacher.yaml`: Gemma 4 26B A4B in vLLM with `--quantization fp8`, `--max-model-len 16384`, `--gpu-memory-utilization 0.92`, `--max-num-seqs 64` and prefix caching on. Put tool declarations first in the prompt so the shared prefix is cached.
- [ ] Write `llm.py` (OpenAI-compatible client, retries, timeouts, a concurrency limit that matches `--max-num-seqs`) and the Gemma 4 call parser, tested against recorded outputs.
- [ ] Run the engine on your laptop or a small CPU container, pointed at the teacher’s URL, so the GPU only serves tokens.
- [ ] Build the graph from the schema section: Send fan-out of k=3 samples per task (temperatures 0.3, 0.7 and 1.0), verify, critique, dedupe, quota gate, audit, persist.
- [ ] Use LangGraph's per-node timeout (added in 1.2; check the exact argument name in the 1.3 docs) at 120 seconds on `rollout`, and a node error handler that records the failure instead of crashing the batch.
- [ ] Checkpoint with `SqliteSaver` to a local file and push a snapshot to the Hub every 10 minutes, so a laptop crash or a teacher restart loses nothing.
- [ ] Write the importers for When2Call, xLAM and Toucan into the canonical schema. Drop Toucan rows that fail to parse and count them.
- [ ] Dedupe with MinHash (datasketch, 0.85 Jaccard on the instruction) plus an exact hash of the call sequence.
- [ ] Enforce quotas: at least 15% no-call, 10% clarify, 15% parallel, 30% multi-step, 10% error recovery, and no template above 2% of the set.
- [ ] For templates where the 26B passes under 30% of the time, swap the teacher to Gemma 4 31B FP8 for that batch only.
- [ ] Keep failed teacher rollouts in a separate table; they seed DPO negatives later.

Tests: the full graph runs on CPU with a fake LLM that replays goldens; kill the process mid-batch, resume, and assert no `traj_id` appears twice; the audit interrupt resumes with `Command(resume=...)`.

**Done when:** 6,000+ verified trajectories in `temper-data` as `v0.1`, the quotas met, the resume test passes, and 90% or more of 200 hand-checked samples are correct. Measure vLLM’s output tokens a second in the first hour (my estimate is 1,500 to 2,500 across 64 requests on an L40S) and resize the budget from that.

### M3: LoRA and DPO by hand (weeks 5 to 6, CPU and the cheapest 48 GB pod)

- [ ] `LoRALinear(base, r, alpha, dropout)`: A initialized Kaiming-uniform, B zeros, scale alpha/r, plus `merge()` and `unmerge()`. Inject into `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`.
- [ ] Parity test: copy the same A and B into a PEFT `LoraConfig` model, run one batch in fp32 on CPU, and compare logits and the gradients of A and B.
- [ ] Sequence log-probs with an assistant-token mask, then the DPO loss: minus log-sigmoid of beta times the difference of the policy-minus-reference log-ratios for chosen and rejected.
- [ ] Parity test against TRL's `DPOTrainer` with `loss_type=["sigmoid"]` and `beta=0.1` on the same 8 pairs: compare the loss and the reward margins TRL logs.
- [ ] `torch.autograd.gradcheck` in float64 on a 2-layer toy model for both modules.
- [ ] GRPO math: group-normalized advantages and the clipped surrogate with DAPO token normalization, compared with TRL's logged loss on a 2-prompt toy run.
- [ ] Train SmolLM3 3B with your LoRA on 1,000 When2Call SFT rows, then with PEFT, and overlay the loss curves.

**Done when:** every parity test is within 1e-3, the curves overlap, and a one-page note derives DPO from the KL-constrained reward objective in your own words.

### M4: SFT on Gemma 4 31B, Ministral 3 14B and Gemma 4 E4B (weeks 6 to 8)

- [ ] Build the SFT mix `sft-v1` (8,000 rows): 60% your trajectories, 20% Toucan, 10% When2Call, 10% xLAM, then re-check quotas. Cut a 6,000-row subset for the 31B, weighted toward hard, multi-step and no-call templates.
- [ ] Render with each family's template, mask the loss to assistant turns (Unsloth `train_on_responses_only`), and print 3 rendered and masked samples per family into the run log.
- [ ] Train Gemma 4 31B (QLoRA, 1 epoch on the subset, 6,144 context) and Ministral 3 14B (bf16 LoRA, 1 epoch), using the configs in the hyperparameter section. Raise batch size until the run uses 40 to 44 GB, then stop.
- [ ] Train Gemma 4 E4B (bf16 LoRA, 2 epochs), saving checkpoints at 2,000, 4,000 and 8,000 rows seen; scoring those answers the data-size question without extra runs.
- [ ] Evaluate on 100 dev tasks once mid-run and at the end: the eval job serves the base model in vLLM with the adapter loaded as a LoRA, so no merge is needed.
- [ ] Run two ablations on E4B at 4,000 rows, 1 epoch each: without no-call rows, and LoRA rank 64.

**Done when:** each model beats its base on the held-out domain and on the test set with a paired 95% CI above zero, and IFEval drops by 2 points or less.

### M5: DPO on on-policy pairs, Ministral 3 14B (weeks 8 to 9)

- [ ] Sample the Ministral 3 14B SFT model 4 times per train task at temperature 0.8 with vLLM and the adapter loaded as a LoRA, then verify every sample.
- [ ] Build pairs from the same task: success against failure, then fewer steps against more steps among successes, then no-call against an unneeded call. Cap 2 pairs per task and about 6,000 pairs in all, including up to 2,000 When2Call preference pairs.
- [ ] Train DPO on Ministral 3 14B (bf16 LoRA). Use the SFT adapter as the policy and the same model with the adapter switched off as the reference, which saves a second copy of the weights.
- [ ] Train with `loss_type=["sigmoid", "sft"]` and `loss_weights=[1.0, 0.2]` if chosen log-probs fall during training (likelihood displacement); start with plain `["sigmoid"]`.

**Done when:** pass^3 rises over the SFT model on the same suite with a CI above zero, and in-domain success does not fall.

### M6: GRPO on Gemma 4 E4B (weeks 9 to 11)

Start from the E4B SFT checkpoint from M4. Path A is the GRPO run in this budget; the multi-turn path B on Ministral 3 8B is a stretch goal.

- [ ] **Single-step GRPO with Unsloth on E4B:** each prompt is a verified trajectory cut at a decision point; the completion is the next assistant turn. The reward replays the prefix in the sandbox, executes the sampled calls, and scores that step, or the whole episode when the turn is a final answer. Load with `fast_inference=False`, as Unsloth requires for Gemma 4 GRPO, and use the 48 GB for 16 generations per prompt.
- [ ] Rewards, each logged separately: success 1.0; valid call format 0.2; schema-valid arguments 0.2; minus 0.05 per step beyond `optimal_steps`; minus 0.5 for any call on a no-call task.
- [ ] Curriculum: before each epoch, keep only prompts where the current model's pass rate over 8 samples is between 10% and 90%, since groups that all pass or all fail give zero advantage.
- [ ] Run 800 to 1,000 steps in two segments, and stop early if held-out success has not moved by step 600.
- [ ] Read 20 random completions every 100 steps and log them to W&B as a table.

**Done when:** mean reward rises over 500+ steps without the format reward saturating first, E4B with GRPO beats E4B with SFT only on the held-out domain with a CI above zero, and three reward-hacking cases are written up with their fixes.

### M7: export and release (weeks 11 to 12)

- [ ] Merge each final adapter into the bf16 base, never into a 4-bit dequantized copy. The 31B needs about 62 GB of RAM for the bf16 merge, so run it as a CPU-only job with 96 GB or more of memory on either provider.
- [ ] Export GGUF Q8\_0 and Q4\_K\_M (Unsloth `save_pretrained_gguf` or llama.cpp’s own conversion script) and check the embedded chat template by diffing a rendered prompt against `apply_chat_template`.
- [ ] Build an FP8 copy of each merged model with llm-compressor so the 31B can be served in vLLM on one 48 GB GPU, plus an AWQ 4-bit copy with the same tool.
- [ ] Score FP8, AWQ, Q8\_0 and Q4\_K\_M on Temper’s test and held-out sets; for E4B and Ministral 3 14B also score bf16, which fits on the card.
- [ ] Write model cards (base, data versions, licenses, metrics with CIs, known failures) and the dataset card (per-source counts and licenses).

**Done when:** Q4\_K\_M and AWQ are within 2 points of the best full-precision build that fits on 48 GB (bf16 where it fits, FP8 for the 31B), and the models, dataset and write-up are on the Hub.

## Running on RunPod or Modal

Any job runs on either provider with one flag: `temper-cloud run configs/jobs/sft_gemma4_31b.yaml --provider runpod` or `--provider modal`. The whole project needs about 40 to 50 hours on an L40S, which is about $45 to $55 on RunPod or $80 to $100 on Modal (my estimate, at Dec 26, 2026 prices, before storage).

### Budget per phase (my estimates, L40S unless noted)

| Phase | Hours | RunPod at $1.09 an hour | Modal at about $1.99 an hour |
| --- | --- | --- | --- |
| M0 smoke and cross-provider resume test | 1 | about $1 | about $2 |
| M2 teacher in vLLM, 6,000 verified runs | 3 to 4 | $3 to $4 | $6 to $8 |
| M3 SmolLM3 curve (A40 on RunPod) | 1 | about $1 | about $2 |
| M4 SFT, Gemma 4 31B, 6,000-row subset, 1 epoch | 6 to 7 | $7 to $8 | $12 to $14 |
| M4 SFT, Ministral 3 14B, 8,000 rows, 1 epoch | 3 to 4 | $3 to $4 | $6 to $8 |
| M4 SFT, Gemma 4 E4B, 8,000 rows, 2 epochs | 2 | about $2 | about $4 |
| M4 ablations, 2 short E4B runs | 1 to 2 | $1 to $2 | $2 to $4 |
| M5 DPO on Ministral 3 14B, sampling and training | 4 to 5 | $4 to $5 | $8 to $10 |
| M6 GRPO path A, E4B, 800 to 1,000 steps | 10 to 12 | $11 to $13 | $20 to $24 |
| Evals at the end of each stage | 5 to 6 | $5 to $7 | $10 to $12 |
| M7 export, FP8 builds and CPU merge | 2 plus CPU time | about $3 | about $5 |
| Buffer for failed runs and reruns | 3 to 4 | $3 to $4 | $6 to $8 |

### What the 40 to 50 hour budget leaves out

Both model families and all three stages stay. The cut comes from doing each stage on fewer models and less data:

- **DPO runs on Ministral 3 14B only.** Gemma 4 31B gets SFT only, so the SFT comparison still spans two families, and DPO’s effect is measured on one. DPO on the 31B moves to stretch goals. Saves about 7 to 10 hours.
- **GRPO path B (multi-turn, Ministral 3 8B) moves to stretch goals.** Path A on E4B is the GRPO result. Saves about 4 to 6 hours.
- **Less data:** M2 stops at 6,000 verified trajectories, the SFT mix is 8,000 rows, and the 31B trains on a 6,000-row subset weighted toward hard and no-call templates, at 6,144 tokens of context. Saves about 8 to 10 hours.
- **Two ablations instead of six:** without no-call rows, and LoRA rank 64. The data-size question is answered from the main E4B run’s checkpoints at 2,000, 4,000 and 8,000 rows seen. Saves about 4 to 5 hours.
- **Fewer evals:** dev checks run once mid-run and at the end of each run, and the full suite runs once per stage. Saves about 3 to 4 hours.

The 3 to 4 hour buffer is the first thing to spend if a run fails; if it goes unused, spend it on DPO for the 31B with half the pairs. RunPod network storage for model caches adds about $18 a month for 200 GB; I did not check Modal’s storage price.

### Which provider for which job

- **RunPod** is about half the price per hour, offers five 48 GB cards, and does not preempt on-demand pods. It suits long training runs. A pod bills until it stops, so the entrypoint always stops it.
- **Modal** bills per second and scales to zero, so it suits the teacher and evals, which run in bursts. It offers only the L40S at 48 GB, and GPU functions can be preempted, so training there leans on Hub checkpoints.
- My suggestion: train on RunPod, serve and evaluate on Modal, and keep both working from week 1 so a shortage on one never blocks you.

### How one job spec runs on both

State lives on the Hugging Face Hub, never on a provider: checkpoints, datasets and each run’s `run.json`. Provider volumes only cache model weights. So switching providers mid-run means stopping the job and starting the same spec with the other flag; it resumes from the newest Hub checkpoint.

| JobSpec field | RunPod | Modal |
| --- | --- | --- |
| `gpu: 48gb-ada` | `gpuTypeIds`: NVIDIA L40S, then NVIDIA RTX 6000 Ada Generation, then NVIDIA L40 | `gpu="L40S"` |
| `gpu: 48gb-any` | adds NVIDIA RTX A6000 and NVIDIA A40 | `gpu="L40S"`, the only 48 GB option |
| `image` | `imageName` set to the registry tag, with registry auth | `modal.Image.from_registry(tag)` |
| `command` | `dockerStartCmd` runs `temper_cloud.entrypoint` with the command | the generic function calls the same entrypoint |
| `max_hours` | entrypoint watchdog stops the pod | `timeout` in seconds, at most 24 hours |
| `secrets` | pod `env` filled from RunPod secrets | `modal.Secret.from_name("temper")` |
| `cache_dir` | network volume mounted at `/cache` | `modal.Volume` mounted at `/cache` |
| `port` (serve) | `ports: ["8000/http"]`; URL `https://<pod-id>-8000.proxy.runpod.net/v1` | `@modal.web_server(8000)`; URL from Modal |
| `idle_minutes` | entrypoint stops the pod after that long with no requests | Modal’s scale-down window |

RunPod pods are created with `POST https://rest.runpod.io/v1/pods` ([API reference](https://docs.runpod.io/api-reference/pods/POST/pods.md)). Modal’s decorators are set at import time, so `modal_app.py` reads the job file from the `TEMPER_JOB_SPEC` environment variable to pick the GPU, timeout and volume.

### What the entrypoint does inside every container

1. Prints GPU name, free VRAM, CUDA and package versions, and fails fast if they do not match the lock.
2. Sets `HF_HOME=/cache/hf` so weights download once per provider.
3. Runs the command with a heartbeat to W&B and a watchdog for `max_hours` and `max_cost_usd`.
4. On SIGTERM, which is how Modal preempts, asks the trainer to save a checkpoint to the Hub, then exits non-zero so Modal retries and the run resumes.
5. On exit, pushes `run.json` and logs to the Hub, then on RunPod stops its own pod through the REST API using `RUNPOD_POD_ID`.

### Commands

```bash
# defaults come from configs/cloud.yaml; --provider overrides
uv run temper-cloud doctor --provider runpod          # checks keys, registry access, GPU availability
uv run temper-cloud serve configs/jobs/teacher.yaml --provider modal
#   -> prints TEMPER_LLM_BASE_URL=https://.../v1 for the engine
uv run temper-engine run --resume                      # on your laptop, against that URL
uv run temper-cloud run configs/jobs/sft_gemma4_31b.yaml --provider runpod
uv run temper-cloud logs sft-gemma4-31b --follow
uv run temper-cloud stop teacher
uv run temper-cloud cost --since 2026-12-26            # hours and dollars per job, from run.json files
```

```yaml
# configs/cloud.yaml
default_provider: runpod
gpu_class: 48gb-ada
images:
  train: ghcr.io/<you>/temper-train:<git-sha>
  serve: ghcr.io/<you>/temper-serve:<git-sha>
hub:
  checkpoints: <you>/temper-ckpt
  data: <you>/temper-data
budget:
  max_cost_per_job_usd: 25
  monthly_cap_usd: 150
```

### VRAM per configuration on 48 GB (my estimates, except where Unsloth gives a figure)

| Configuration | Sequence length | Batch × accumulation | VRAM |
| --- | --- | --- | --- |
| Gemma 4 31B QLoRA r=32, gradient checkpointing | 6,144 | 2 × 8 | 32 to 40 GB (22 GB at Unsloth’s defaults) |
| Ministral 3 14B bf16 LoRA r=32, vision frozen | 8,192 | 1 × 16 | 38 to 44 GB |
| Gemma 4 E4B bf16 LoRA r=16 | 8,192 | 4 × 4 | 30 to 36 GB |
| Ministral 3 14B DPO, bf16 LoRA | 4,096 | 1 × 32 | 40 to 46 GB; QLoRA if it does not fit |
| E4B GRPO path A, 16 generations of 1,024 tokens | 2,048 prompt | 16 completions | 32 to 40 GB |
| Teacher 26B A4B FP8 in vLLM, 64 sequences | 16,384 | n/a | about 44 GB at 0.92 utilization |

Aim for 40 to 44 GB on every training run: raise batch size before sequence length, and keep 4 GB free for memory spikes. If a run does not fit, apply the levers in order: 4-bit base, gradient checkpointing, packing or padding-free batches, paged 8-bit AdamW, smaller rank, shorter context.

### Checkpointing and resume rules

- `HubCheckpointCallback` pushes the adapter, optimizer, scheduler, RNG states and `trainer_state.json` every 200 steps (100 for GRPO) to branch `run/<run_id>` of `temper-ckpt`, keeping the last 2.
- Every CLI command takes `--resume`; it calls `find_latest(run_id)`, downloads that checkpoint and passes it to `trainer.train(resume_from_checkpoint=...)`.
- Each run writes `run.json` (git commit, image tag, dataset tag, config hash, provider, GPU name, start and end times) next to its first checkpoint, which is what `temper-cloud cost` reads.
- Keep each job segment under 6 hours with `max_steps`, so preemption or a provider switch costs at most one segment’s tail.

## Hyperparameter starting points

These are starting points to tune, not answers, sized for one 48 GB GPU. Change one thing at a time and log every run with its config hash.

### SFT

| Setting | Gemma 4 31B | Ministral 3 14B | Gemma 4 E4B |
| --- | --- | --- | --- |
| Method | QLoRA, NF4 with double quantization | bf16 LoRA (dequantized from FP8) | bf16 LoRA |
| Data | 6,000-row subset of `sft-v1` | `sft-v1`, 8,000 rows | `sft-v1`, 8,000 rows |
| Rank / alpha / dropout | 32 / 64 / 0 | 32 / 64 / 0 | 16 / 32 / 0 |
| Target modules | q, k, v, o, gate, up, down | same, language model only | same |
| Learning rate | 8e-5 | 1e-4 | 1e-4 |
| Schedule | cosine, 3% warmup | cosine, 3% warmup | cosine, 3% warmup |
| Per-device batch × accumulation | 2 × 8 | 1 × 16 | 4 × 4 |
| Epochs | 1 | 1 | 2 |
| Max sequence length | 6,144 | 8,192 | 8,192 |
| Optimizer | paged\_adamw\_8bit, weight decay 0.01, clip 1.0 | adamw\_8bit | adamw\_8bit |
| Loss | assistant turns only | assistant turns only | assistant turns only |
| Seed | 3407 | 3407 | 3407 |

Unsloth's own Gemma 4 text recipe uses r=8, alpha 8 and a learning rate of 2e-4 for short runs; the higher rank here uses the spare memory, and the lower rate suits a full epoch on 6,000 to 8,000 rows.

### DPO

| Setting | Ministral 3 14B |
| --- | --- |
| `beta` | 0.1 (TRL default); if the buffer allows, one sweep at 0.05 |
| `loss_type` | `["sigmoid"]`; add `"sft"` at weight 0.2 if chosen log-probs fall |
| Learning rate | 5e-6 (TRL's 1e-6 default is meant for full fine-tuning) |
| Pairs | about 6,000 |
| Effective batch | 32 pairs |
| Epochs | 1 |
| `max_length` | 4,096 |
| Warmup | 10% |
| Reference | same model with the adapter switched off |

### GRPO

TRL 1.19.0's `GRPOConfig` defaults, read from its source: `loss_type="dapo"`, `beta=0.0`, `epsilon=0.2`, `num_generations=8`, `max_completion_length=512`, `scale_rewards="group"`, `learning_rate=1e-6`, `temperature=1.0`, `use_vllm=False`.

| Setting | Path A, Gemma 4 E4B, Unsloth (in budget) | Path B, Ministral 3 8B, TRL (stretch goal) |
| --- | --- | --- |
| `num_generations` | 16 | 16 |
| `max_completion_length` | 1,024 | 1,024 |
| `learning_rate` | 5e-6 | 3e-6 |
| `loss_type` | dapo | dapo |
| `beta` | 0.0, then try 0.02 if outputs drift from SFT | 0.02 |
| `epsilon` / `epsilon_high` | 0.2 / 0.28 (DAPO's clip-higher) | 0.2 / 0.28 |
| `mask_truncated_completions` | True | True |
| `temperature` / `top_p` | 1.0 / 1.0 | 1.0 / 1.0 |
| `use_vllm` | False (Unsloth needs `fast_inference=False` for Gemma 4) | True, `vllm_mode="colocate"`, `vllm_gpu_memory_utilization=0.35` |
| `max_tool_calling_iterations` | n/a | 8 |
| Prompts per step | 4 (64 completions) | 2 (32 completions) |
| Steps | 800 to 1,000 | 300 to 500 |
| LoRA | r 16, alpha 32 | r 16, alpha 32 |
| Reward weights | success 1.0, format 0.2, args 0.2, extra steps minus 0.05 each, no-call violation minus 0.5 | success from `get_reward()`, plus the same penalties |

### Sampling

| Use | Settings |
| --- | --- |
| Teacher rollouts | temperatures 0.3, 0.7 and 1.0, top\_p 0.95, top\_k 64 |
| DPO on-policy samples | temperature 0.8, 4 per task, vLLM with the adapter as a LoRA |
| Eval success@1 | greedy |
| Eval pass^3 | each family's recommended sampling: Gemma 4 temperature 1.0, top\_p 0.95, top\_k 64; Ministral 3 temperature 0.1 |

## Evaluation protocol and metrics

Every model at every stage is scored on the same fixed task sets with paired statistics, so a claim like "DPO helped" always comes with a confidence interval. Base models are scored first, before any training, as the zero row.

### Task sets

| Set | Source | Size | Used for |
| --- | --- | --- | --- |
| dev | 5 training domains, dev seeds | 100 tasks | Checkpoint selection only |
| test | 5 training domains, test seeds | 300 tasks | In-domain results |
| heldout | pr\_review, never in training data | 100 tasks | Generalization, the headline number |
| When2Call test | NVIDIA | full test split | No-call and clarify behaviour |
| BFCL v4 subset | bfcl-eval 2026.3.23 | simple, multiple, parallel, irrelevance, multi-turn base | External function-calling check |
| IFEval | lm-eval 0.4.13 | full | General instruction-following regression |

Freeze the dev, test and held-out task lists by hash at the end of M1, and never edit them afterwards. If a verifier bug is found, fix it, bump the sandbox version and re-score every model.

### Metrics

- **success@1:** share of tasks the verifier passes, greedy decoding.
- **pass^3:** share of tasks that pass on all 3 sampled runs, which measures reliability, not luck.
- **No-call accuracy:** on no-call and clarify tasks, the share answered without a tool call or with a clarifying question.
- **Call quality:** invalid-call rate, invented-tool rate, argument exact match against the golden call where one exists.
- **Efficiency:** steps over `optimal_steps`, tokens out per task.
- **Regression:** IFEval prompt-level strict accuracy.

### Statistics

- Compare two models on the same tasks with a paired bootstrap: 10,000 resamples of tasks, report the mean difference and its 95% interval.
- A claim counts only when the interval excludes zero. With 100 held-out tasks, expect to detect differences of roughly 8 to 10 points (my estimate); for smaller effects, add tasks rather than seeds.
- Report every table with n, the seeds and the dataset tag.

### How models are served for eval

- During training: an eval job on the same provider serves the base model in vLLM with each checkpoint’s adapter loaded as a LoRA, on the dev set only. For the 31B, try LoRA on the FP8 base first; if vLLM refuses that combination, merge and build an FP8 copy for eval.
- Stage results: the model served in vLLM through `temper-cloud serve`, called through temper-eval’s own OpenAI-compatible client. Ministral uses its own tool parser.
- Final results: bf16 where it fits (E4B, Ministral 3 14B), FP8 for the 31B, plus GGUF Q8\_0 and Q4\_K\_M in llama-server, so the quantization cost is visible.

### Contamination checks

- 13-gram overlap between every training row and every eval instruction; drop overlapping training rows.
- Run the Olmo 3 7B control through SFT on the same data: its open pretraining data lets you search for your task text directly.

### The results table to publish

| Family | Stage | success@1 test | success@1 heldout | pass^3 heldout | No-call acc. | BFCL subset | IFEval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma 4 31B | base |  |  |  |  |  |  |
| Gemma 4 31B | SFT |  |  |  |  |  |  |
| Ministral 3 14B | base |  |  |  |  |  |  |
| Ministral 3 14B | SFT |  |  |  |  |  |  |
| Ministral 3 14B | DPO |  |  |  |  |  |  |
| Gemma 4 E4B | base |  |  |  |  |  |  |
| Gemma 4 E4B | SFT |  |  |  |  |  |  |
| Gemma 4 E4B | GRPO |  |  |  |  |  |  |

Alongside it: the ablation table from M4, GRPO reward curves split by reward part, and the three reward-hacking write-ups. The working title from the five-project doc still fits: "What 45 GPU hours buys: SFT, DPO and GRPO on two model families".

## Failure modes and debugging

Most post-training bugs are silent: the loss goes down and the model still gets worse. Each row below says what you will see, what to check first, and the fix.

| Symptom | Likely cause | First check | Fix |
| --- | --- | --- | --- |
| E4B SFT loss starts at 13 to 15 | Expected for these models per Unsloth | Is it falling? | Nothing; alarm only at 100 or more, which means gradient accumulation is wrong |
| Model answers in garbage after a code change | `use_cache=False` on E4B | grep the config and generate kwargs | Keep the cache on |
| Good in the notebook, bad in llama-server | Chat template or EOS token differs after GGUF export | Diff the rendered prompt from the GGUF against `apply_chat_template` | Re-export with the right template; add the diff as a test in M7 |
| Model repeats the user or the tool output | Loss computed on non-assistant tokens | Print a decoded sample with masked tokens shown as `_` | Fix `masking.py`; add a test that only assistant tokens have labels |
| Tool calls never parse | Template renders tools in one format, parser expects another | Run the parser on 20 raw generations | Parse Gemma's `<\|tool_call>` blocks, Mistral's own format, and Hermes only for imports |
| Model calls tools on every task | Too few no-call rows, or no-call rows lost in dedupe | Quota table in the manifest | Restore 15%+ no-call; add When2Call rows |
| DPO: chosen log-probs fall along with rejected | Likelihood displacement | W&B `logps/chosen` | Add the `sft` loss term at 0.2, lower beta or the learning rate |
| DPO: no gain over SFT | Pairs too easy, or pairs differ in ways the verifier ignores | Mean reward margin at step 0 | Use harder pairs: same-task success against near-miss failure |
| GRPO: reward flat at zero | Every group all-fail, so advantages are zero | Share of groups with mixed outcomes | Curriculum filter (10% to 90% pass rate), or start from a stronger SFT checkpoint |
| GRPO: format reward maxes out, success does not move | Format is easier to earn than success | Plot each reward part separately | Lower the format weight to 0.1 or gate it on a valid tool name |
| GRPO: reward rises but held-out success falls | Reward hacking | Read 20 completions at high reward | Close the loophole in the verifier, re-run from the last good checkpoint, write it up |
| GRPO: completions hit the length limit | Rambling or long thinking | Share of truncated completions | Keep `mask_truncated_completions=True`; turn thinking off; shorten the prompt |
| CUDA out of memory | Sequence too long or too many generations | `torch.cuda.max_memory_allocated()` per step | Memory levers in order (cloud section) |
| NaN loss | fp16 overflow, or a learning rate too high for the 31B | First step with NaN | Train in bf16, which every 48 GB card here supports; halve the learning rate |
| Ministral fails to load or trains slowly | FP8 weights loaded as-is | dtype of the loaded weights | Dequantize to bf16 first, then quantize to NF4 for QLoRA |
| Engine duplicates after resume | Rollout IDs not deterministic | Count distinct `traj_id` | Derive IDs from task, model and sample index only |
| SQLite locked or corrupted | Database on a network volume or shared drive | Path of the database | Keep it on local disk and copy snapshots out |
| Teacher throughput far below plan | Prefix cache missed, too few slots | vLLM’s metrics endpoint | Put tool declarations first and stable; raise max-num-seqs while the KV cache allows |
| Run killed mid-epoch | Session or idle limit | Time since session start | 6-hour segments, `--resume`, checkpoints every 200 steps |

### Cloud failures

| Symptom | Likely cause | First check | Fix |
| --- | --- | --- | --- |
| RunPod bill keeps growing after a job ended | Pod never stopped | `temper-cloud cost` and the RunPod console | Fix the entrypoint’s self-stop; add a daily job that stops any pod older than its `max_hours` |
| Modal job restarts from step 0 | Preempted before the first Hub checkpoint | Modal’s logs show a restart | Checkpoint at step 50 as well as every 200 |
| No L40S available | Capacity on that provider | `temper-cloud doctor` | Switch provider, or use `48gb-any` on RunPod for jobs that need no FP8 |
| vLLM fails to start with FP8 | Ampere card (A6000, A40) picked | GPU name in the entrypoint’s first log line | Pin `48gb-ada`, or serve the AWQ build |
| Every job spends 10+ minutes downloading weights | Cache volume not mounted, or a new provider | `HF_HOME` path in the log | Mount the provider volume at `/cache`; warm it once with a download-only job |
| Same job, different results per provider | Different image or driver | `run.json` on both runs | Same image tag; compare torch and CUDA versions printed at start |
| Teacher URL refuses connections | RunPod proxy port or Modal endpoint not ready | `temper-cloud logs teacher` | Wait for vLLM’s ready line; `serve` should poll `/v1/models` before printing the URL |

### Debugging habits

- Overfit 32 examples before every new training script; if the loss will not go near zero, the bug is in data or masking.
- Keep a `debug` config for each stage: 50 steps, 64 examples, sequence length 1,024, runs on any 48 GB pod in minutes.
- Log 5 rendered training samples and 20 generations per eval to W&B as tables, every run.
- When two runs disagree, diff their `run.json` first.

## Risks, stretch goals and reading list

The biggest risk is the library stack moving under you: Unsloth already holds TRL, Transformers, torch and datasets one or more releases behind, so lock everything in week 1 and upgrade only between milestones.

### Risks

| Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- |
| Spend runs past plan | Medium | Real money billed by the second | `max_cost_usd` per job, a monthly cap in `cloud.yaml`, `temper-cloud cost` after every session; the 3 to 4 hour rerun buffer is the only slack |
| A pod left running | Medium | Bills by the hour while idle | Entrypoint self-stop, idle timeout on serve jobs, a daily check that stops stale pods |
| No L40S free on one provider | Medium | Lost days | Both providers working from M0; RunPod’s other Ada cards as fallback |
| Modal preempts long training runs | Medium | Lost minutes per preemption | Checkpoint at step 50 and every 200; train on RunPod by default |
| Gemma 4 31B QLoRA does not fit 6k context at batch 2 | Medium | Slower runs | Drop to batch 1 with more accumulation, or 4k context; Unsloth's 22 GB figure leaves room |
| Unsloth's GRPO path does not support `environment_factory` | Medium | Path B needs plain TRL | Path B is now a stretch goal on plain TRL and Ministral 3 8B |
| vLLM refuses LoRA on an FP8 base for the 31B | Medium | Slower evals | Merge and build an FP8 copy per eval stage |
| Sandbox too easy, so the base models already score high | Medium | No room to show gains | Score base models at the end of M1; the 31B will score higher than E4B, so add harder templates (6+ steps, error recovery) before M2 |
| Verifier bugs that reward hacking exposes | High | Wasted GRPO hours | Treat each as a finding; bump the sandbox version and re-score |
| Held-out domain leaks through public data | Low | Overstated generalization | 13-gram overlap check; report it |
| Licenses change on a dataset card | Low | Release blocked | Per-row `license` column; rebuild without that source |

### Stretch goals

- **Multi-turn RL at scale:** run path B on all domains with rewards only at the end of an episode, and compare with path A per GPU hour.
- **Distillation:** train E4B on the 26B teacher's token probabilities (top-k logits saved during M2), not only its text.
- **Model merging:** merge the SFT and GRPO adapters with TIES or DARE and compare with each alone.
- **Voice to tools:** fine-tune Gemma 4 E4B's audio input so a spoken request becomes a tool call.
- **Async GRPO:** TRL 1.19 ships an `AsyncGRPOTrainer`; try it with a separate llama-server or vLLM rollout worker.
- **Watchtower round two:** retrain DPO on operator approvals and rejections from Watchtower, and measure the change on the same held-out set.
- **Cut to fit 40 to 50 hours, first in line if budget frees up:** DPO on Gemma 4 31B (about 7 to 10 hours), GRPO path B on Ministral 3 8B (4 to 6 hours), and the four dropped SFT ablations (4 to 5 hours).

### Reading list

Read each one just before the milestone that uses it.

- M3: [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://arxiv.org/abs/2305.14314), [DPO](https://arxiv.org/abs/2305.18290).
- M2 and M4: [When2Call](https://arxiv.org/pdf/2504.18851), [Toucan](https://arxiv.org/abs/2510.01179v1), Gemma 4's [function-calling guide](https://ai.google.dev/gemma/docs/capabilities/function-calling) and [prompt formatting](https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4).
- M5: TRL's DPO trainer docs, including the list of loss types and the `sft` term.
- M6: [DeepSeekMath](https://arxiv.org/abs/2402.03300) (where GRPO comes from), [DAPO](https://arxiv.org/abs/2503.14476), [Dr. GRPO](https://arxiv.org/abs/2503.20783), and TRL's [GRPO trainer guide](https://huggingface.co/docs/trl/main/en/grpo_trainer).
- Eval: [τ-bench](https://arxiv.org/abs/2406.12045) for pass^k.
- Tooling: [Unsloth's Gemma 4 training guide](https://unsloth.ai/docs/fr/modeles/gemma-4/train) and the LangGraph 1.x changelog in the [LangChain docs](https://docs.langchain.com/oss/python/releases).

### Sources opened for this plan

- [Five AI/ML gap projects](https://claude.ai/artifact/ACNTKfwgZ9ct4e1Us54mfQ), the parent plan
- [Unsloth: train Gemma 4](https://unsloth.ai/docs/fr/modeles/gemma-4/train)
- [Google: Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
- [Google: function calling with Gemma 4](https://ai.google.dev/gemma/docs/capabilities/text/function-calling-gemma4.md.txt)
- [Ministral 3 8B Instruct 2512 model card](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512) and [Ministral 3 14B Instruct 2512 (Red Hat copy)](https://huggingface.co/RedHatAI/Ministral-3-14B-Instruct-2512)
- [When2Call train files](https://huggingface.co/datasets/nvidia/When2Call/tree/main/train)
- [Toucan-1.5M dataset card](https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M/blob/main/README.md)
- [TRL GRPO trainer guide](https://huggingface.co/docs/trl/main/en/grpo_trainer), plus the `trl` 1.19.0 wheel's `grpo_config.py`, `dpo_config.py` and `sft_config.py` for defaults
- [RunPod pricing](https://www.runpod.io/pricing) and [RunPod create-pod API](https://docs.runpod.io/api-reference/pods/POST/pods.md)
- [Modal pricing](https://modal.com/pricing), [Modal GPUs](https://modal.com/docs/guide/gpu), [Modal timeouts](https://modal.com/docs/guide/timeouts) and [Modal preemption](https://modal.com/docs/guide/preemption)
- PyPI metadata for every pinned package, read Dec 13 and Dec 26, 2026
