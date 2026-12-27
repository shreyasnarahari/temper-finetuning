"""Serve a tiny random model inside the serving image and check what the launcher relies on.

Run it in the image with a GPU: python check_serving.py
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from temper_cloud.entrypoint import server_activity
from temper_cloud.readiness import http_probe, wait_ready

PORT, KEY, MODEL = 8000, "local-check-key", "tiny-random"
BASE = f"http://127.0.0.1:{PORT}/v1"


def write_model(directory: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    words = ["<unk>", "<s>", "</s>", *(f"w{i}" for i in range(125))]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>", bos_token="<s>", eos_token="</s>"
    ).save_pretrained(directory)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=2,
    )
    LlamaForCausalLM(config).half().save_pretrained(directory)


def main() -> None:
    directory = Path(tempfile.mkdtemp())
    write_model(directory)
    command = ["vllm", "serve", str(directory), "--served-model-name", MODEL, "--port", str(PORT)]
    command += ["--dtype", "float16", "--max-model-len", "64", "--enforce-eager"]
    command += ["--gpu-memory-utilization", os.environ.get("GPU_FRACTION", "0.4")]
    log = open(directory / "server.log", "wb")
    server = subprocess.Popen(
        command, env={**os.environ, "VLLM_API_KEY": KEY}, stdout=log, stderr=subprocess.STDOUT
    )
    report: dict[str, object] = {}
    try:
        started = time.monotonic()
        wait_ready(
            http_probe(BASE, KEY),
            MODEL,
            timeout=float(os.environ.get("READY_SECONDS", "150")),
            interval=1,
            still_alive=lambda: server.poll() is None,
        )
        report["ready_seconds"] = round(time.monotonic() - started, 1)
        report["status_without_key"] = httpx.get(f"{BASE}/models").status_code
        activity = server_activity(PORT)
        before = activity()
        for _ in range(3):
            http_probe(BASE, KEY)()
        after_probes = activity()
        reply = httpx.post(
            f"{BASE}/completions",
            headers={"Authorization": f"Bearer {KEY}"},
            json={"model": MODEL, "prompt": "w1 w2 w3", "max_tokens": 8, "ignore_eos": True},
            timeout=60,
        )
        report["generated_tokens"] = reply.json()["usage"]["completion_tokens"]
        time.sleep(1)
        after_request = activity()
        report["activity"] = {
            "before": before,
            "after_probes": after_probes,
            "after_request": after_request,
        }
        report["passed"] = (
            report["status_without_key"] == 401
            and report["generated_tokens"] == 8
            and before is not None
            and before == after_probes
            and after_request is not None
            and after_request[1] == before[1] + 1
        )
    except Exception as error:
        report.update(passed=False, error=f"{type(error).__name__}: {error}")
        print((directory / "server.log").read_text("utf-8", "replace")[-4000:], file=sys.stderr)
    finally:
        server.terminate()
        try:
            server.wait(30)
        except subprocess.TimeoutExpired:
            server.kill()
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
