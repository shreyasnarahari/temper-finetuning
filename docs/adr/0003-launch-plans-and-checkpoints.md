# 0003 · Launch plans, spend limits and checkpoint commits

2026-12-26 · Accepted · Affects `temper_cloud`, `temper_train` and later training stages

## Providers receive a plan, not a bare job

The source signature is `submit(job: JobSpec)`. Exactly-once submission also needs an attempt ID, and a
bounded launch needs a deadline and a price. Adapters therefore take a `SubmissionPlan`, which holds the
resolved job. `JobSpec` and `Endpoint` follow the source, plus `cpu` and `requires_fp8`.

## Spend

- Money is integer micro-dollars. Costs round up and balances round down.
- A launch reserves its worst case in a local SQLite ledger before it contacts a provider. The ledger is
  in `~/.local/state/temper`, because locking is unreliable on Windows-mounted drives.
- The Modal rate includes the CPU and memory that Modal bills separately. An L40S with 4 cores and
  32 GiB costs $2.44 an hour. The source plan's $1.99 covers the GPU alone.
- Prices older than 30 days stop a launch.
- Only a definite refusal releases a reservation. Once a request may have been accepted, or a handle
  exists, the attempt is `unknown` until the provider has said how it ended.
- `max_cost_usd` covers a run with all its launches. The limits in the job files are written for RunPod.
  Modal costs about twice as much and ends most of them early, which a launch says.
- A restarted container subtracts the time that earlier containers of the same attempt used. Reaching a
  limit exits with 79, which is never retried. Preemption exits with 75, which is.

## Checkpoints

- A step is two commits: the payload, then a manifest with sizes and SHA-256 digests. A step without a
  manifest does not exist as far as restore is concerned.
- Each commit names its parent, so a stale writer is refused by the Hub itself.
- Requests are repeated for half a minute after a transient error. A commit carries a digest of its
  content in its description. That tells our own commit, whose reply was lost, from another writer's.
- The trainer commits a marker just before its first update. If a run has a marker and no usable
  checkpoint, resume stops with 77 instead of starting again from step zero.
- The smoke trainer stores tensors as safetensors and the rest as JSON, so restoring it never unpickles
  downloaded data. Hugging Face trainers keep their own formats.
- A pinned milestone is a Hub tag, so retention cannot remove the revision it names.
