# M0 · CPU checkout and offline suite

Local run on 2026-12-26 at commit `791fd4c` (WSL2, 8 cores). `.github/workflows/cpu.yml` runs the same
commands. Its [first hosted run](https://github.com/shreyasnarahari/temper-finetuning/actions/runs/51996723619) passed all 7 jobs at the
later commit `53f4825`.

| Item | Value |
| --- | --- |
| Python | 3.12.16 |
| uv | 0.14.0 |
| `uv.lock` SHA-256 | `96639e2cbfe4b053597032ba4ea86c05c97bc9fe0c7a81fc9226526479986164` |
| CPU environment | `uv sync --locked` (torch 2.14.0+cpu, huggingface-hub 2.7.0) |
| Parity environment | `uv sync --locked --no-default-groups --group dev --group parity` (huggingface-hub 1.33.0) |

| Check | Result | Exit |
| --- | --- | ---: |
| `uv lock --check` | current | 0 |
| `uv run ruff check .` | clean | 0 |
| `uv run ruff format --check .` | 80 files | 0 |
| `uv run pytest`, CPU environment | 308 passed, 2 skipped | 0 |
| `pytest tests/train`, parity environment | 55 passed, 0 skipped | 0 |
| Each member installed alone with `uv run --isolated --package` | 5 of 5 import, with only their declared members. Checked at `3d01ee7`; the members' dependencies have not changed since | 0 |

The CPU suite was run as three parallel parts (207 + 2 + 99). The parts cover every test once.

## Skipped tests

| Test | Reason |
| --- | --- |
| `tests/cloud/test_resume_trace.py::test_the_live_traces_match` | 01F has not run on RunPod and Modal |
| `tests/train/test_hf_callback.py` | Needs transformers. Runs and passes in the parity environment |

The suite blocks every outbound connection except loopback and removes credentials from the
environment (`tests/conftest.py`). `test_outbound_network_is_blocked` proves the block works.
