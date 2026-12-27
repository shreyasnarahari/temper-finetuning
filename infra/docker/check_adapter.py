"""Prove that `temper-eval serve-adapter` makes vLLM answer with the adapter, not with the base.

    # 1. In the parity environment, with the real tokenizer in ~/.cache/temper/tokenizers:
    PYTHONPATH=tests python infra/docker/check_adapter.py prepare /tmp/check
    # 2. In the serving image, on any NVIDIA card, with /tmp/check mounted:
    python check_adapter.py serve /check

`prepare` writes a toy Ministral, a trained toy adapter in our checkpoint format, and the
log-probabilities that transformers gives for both. `serve` compares them with the server's.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

NAME, PORT = "sft-toy", 8000
PROMPT = [1, 3, *range(1000, 1040), 4]


def prepare(target: Path) -> None:
    import dpotoy
    import torch
    import yaml
    from temper_train.checkpoint import CheckpointWriter, Position
    from temper_train.models import attach
    from temper_train.store import LocalStore
    from tinymodels import tiny

    shutil.rmtree(target, ignore_errors=True)
    model = tiny(dpotoy.NAME, 131072)
    model.save_pretrained(target / "base")
    tokenizers = Path.home() / ".cache/temper/tokenizers/ministral-3-14b"
    shutil.copy(tokenizers / "tekken.json", target / "base")

    def scores(found: Any) -> list[float]:
        ids = torch.tensor([PROMPT])
        with torch.no_grad():
            logits = found(input_ids=ids).logits[0, :-1]
        return torch.log_softmax(logits, -1).gather(1, ids[0, 1:, None])[:, 0].tolist()

    expected = {"base": scores(model)}
    wrapped, _ = attach(model, dpotoy.config(adapter={"rank": 8, "alpha": 16}))
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, parameter in wrapped.named_parameters():
            if ".lora_B." in name:
                parameter.copy_(0.05 * torch.randn(parameter.shape, generator=generator))
    expected["adapter"] = scores(wrapped)
    wrapped.save_pretrained(target / "checkpoint")
    (target / "checkpoint" / "rng_state.pth").write_bytes(b"x")
    store = LocalStore(target / "store", "sft-toy")
    writer = CheckpointWriter(store, attempt_id="a", identity={"stage": "sft"})
    revision = writer.save(target / "checkpoint", Position(1, 0, 0), ["rng_state.pth"])
    manifest = json.loads(store.read_bytes("checkpoints/step-000001/manifest.json"))
    digest = manifest["files"]["adapter_model.safetensors"]["sha256"]
    parent = {"run": "sft-toy", "step": 1, "revision": revision, "adapter_sha256": digest}
    config = {"parent": parent, "adapter": {"rank": 8}}
    (target / "run.yaml").write_text(yaml.safe_dump(config), "utf-8")
    (target / "expected.json").write_text(json.dumps(expected), "utf-8")


def serve(source: Path) -> dict[str, Any]:
    import httpx

    command = [sys.executable, "-c", "from temper_eval.cli import app; app()", "serve-adapter"]
    command += ["--config", str(source / "run.yaml"), "--served-model-name", NAME, "--"]
    command += ["vllm", "serve", str(source / "base"), "--port", str(PORT), "--dtype", "float16"]
    command += ["--tokenizer-mode", "mistral", "--enforce-eager", "--max-model-len", "256"]
    command += ["--gpu-memory-utilization", os.environ.get("GPU_FRACTION", "0.5")]
    command += ["--limit-mm-per-prompt", '{"image": 0}', "--max-num-seqs", "4"]
    environment = {**os.environ, "TEMPER_STORE_DIR": str(source / "store")}
    log = open("/tmp/server.log", "wb")
    server = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{PORT}/v1"
    try:
        for _ in range(150):
            time.sleep(1)
            if server.poll() is not None:
                raise RuntimeError("the server ended")
            try:
                cards = {c["id"]: c for c in httpx.get(f"{base}/models").json()["data"]}
                break
            except httpx.TransportError:
                continue
        else:
            raise RuntimeError("the server did not start")

        def scores(model: str) -> list[float]:
            body = {"model": model, "prompt": PROMPT, "max_tokens": 1, "echo": True, "logprobs": 0}
            reply = httpx.post(f"{base}/completions", json=body, timeout=60).json()
            return reply["choices"][0]["logprobs"]["token_logprobs"][1 : len(PROMPT)]

        found = {"adapter": scores(NAME), "base": scores(f"{NAME}-base")}
    except Exception as error:
        text = Path("/tmp/server.log").read_text("utf-8", "replace")
        return {"passed": False, "error": repr(error), "log": text[-3000:]}
    finally:
        server.terminate()
        server.wait(30)
    expected = json.loads((source / "expected.json").read_text("utf-8"))

    def distance(left: list[float], right: list[float]) -> float:
        return max(abs(a - b) for a, b in zip(left, right, strict=True))

    report = {
        "card": {k: cards[NAME].get(k) for k in ("root", "parent")},
        "adapter_error": distance(found["adapter"], expected["adapter"]),
        "base_error": distance(found["base"], expected["base"]),
        "adapter_against_base": distance(expected["adapter"], expected["base"]),
    }
    close = max(report["adapter_error"], report["base_error"]) < report["adapter_against_base"] / 10
    named = report["card"]["parent"] == f"{NAME}-base"
    return {"passed": close and named and "sft-toy@" in report["card"]["root"], **report}


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]))
    else:
        result = serve(Path(sys.argv[2]))
        print("RESULT " + json.dumps(result))
        sys.exit(0 if result["passed"] else 1)
