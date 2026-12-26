# M2 · Data engine evidence

No teacher has run. There is no dataset `v0.1`, no audit and no measured throughput.

## Measured

| Check | Result | Reproduce |
| --- | --- | --- |
| SIGKILL at 8 points, then restart | 8 of 8 end identical to an uninterrupted control. Up to 18 launches were repeated, always replies that were lost in flight | `PYTHONPATH=tests python tests/engine_child.py compare docs/results/m2/recovery.json` |
| Disk lost after 40 attempts, last upload restored | Identical to the control. The upload held 24 attempts | same, `cold_restore` |
| Full campaign with the v0.1 settings and a scripted teacher | 6,000 rows from 18,567 attempts in 398 batches, all quotas met, 12 audit blocks | [rehearsal.json](rehearsal.json) |
| Release of that size, with failures and imports | 23,561 rows built in 5 s, validated in 17 s, every kept row replayed, 0 problems | same |
| Golden solutions against the critique rules | 1,200 of 1,200 pass, none overlaps evaluation text | `tests/engine/test_nodes.py` runs 300 of them |
| Real vLLM 0.36.0, tiny random model, real Gemma template, local GTX 1650 | 45 of 45 streamed requests logged, 45 of 45 oversized prompts refused before sending, wrong key and short context refused | by hand, script not kept |
| Same server killed in mid-campaign | The run stopped after the one batch that got no answer | by hand, script not kept |

The rehearsal shows that the quotas can be met and what the engine costs. Its teacher makes 30%
mistakes because it was told to, so it says nothing about yield or quality.

## Public data

[imports.json](imports.json) accounts for every raw row. [eligibility.json](eligibility.json) compares the
supply with the needs of M3, M4 and M5.

| Pool | Raw | Selected | Excluded for provenance | Excluded for overlap |
| --- | ---: | ---: | ---: | ---: |
| When2Call SFT | 15,000 | 3,000 | 0 | 5 |
| When2Call preferences | 9,000 | 3,000 | 0 | 3 |
| Toucan, 10 of 87 files | 113,445 | 6,000 | 3,245 | 60 |
| xLAM | – | 0 | gated, not acquired | – |

Checks run in a fixed order, so the provenance column only counts rows that had passed the earlier ones.

- **Qwen in Toucan.** 14,386 of the 113,445 rows (12.7%) have a question written by Qwen3-32B, although
  their configuration is called "Kimi-K2" or "OSS". In one file it is half. The importer checks every row.
- **When2Call has no direct answers.** Of its 3,000 selected SFT rows, 1,503 refuse, 1,496 ask and 1
  answers.
- **Toucan's "irrelevant" subset** has no quality rating and is therefore excluded.

## Not measured

Teacher output, parser failures on real text, tokens per second, verified rows per billed hour,
per-template yield, fallback routing, human audits, Hub uploads.
