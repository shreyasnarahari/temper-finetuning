"""Serve every toy build with the production command and ask what a scored run relies on.

# 1. In the training image: tests/rehearse_export.py build <workspace>
# 2. In the serving image, on any NVIDIA card, from the repository root:
python infra/docker/check_exports.py <workspace>/<model> [artifact ...]
"""

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import torch
from temper_cloud.entrypoint import server_activity
from temper_engine.llm import ChatEndpoint
from temper_eval import servercheck

KEY = "local-check-key"
# The toys have no image processor, so vLLM must not look for one.
NO_MEDIA = {"ministral-3-14b": {"image": 0}, "": {"image": 0, "audio": 0, "video": 0}}
SMALL_CARD = ["--dtype", "float16", "--enforce-eager", "--max-num-seqs", "4"]


def wait(url: str, server: subprocess.Popen, seconds: int = 170) -> None:
    for _ in range(seconds * 2):
        if server.poll() is not None:
            raise RuntimeError(f"the server ended with {server.returncode}")
        try:
            if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(0.5)
    raise RuntimeError("the server did not start")


async def distances(endpoint: ChatEndpoint, document: Any, expected: Any) -> dict[str, float]:
    """Mean error of the 20 likeliest first tokens, against the merged model and the bare base."""
    errors: dict[str, list[float]] = {"merged": [], "base": []}
    options = {"max_tokens": 1, "logprobs": True, "top_logprobs": 20}
    for number, body in enumerate(servercheck.requests(document, endpoint)):
        asked = {**body, **options, "return_tokens_as_token_ids": True}
        choice = (await endpoint.complete(asked))["choices"][0]
        if not (choice.get("logprobs") or {}).get("content"):
            continue  # llama-server gives none when the first token ends the reply
        rows = choice["logprobs"]["content"][0]["top_logprobs"]
        ids = [r["id"] if "id" in r else int(r["token"].removeprefix("token_id:")) for r in rows]
        served = torch.tensor([row["logprob"] for row in rows])
        for kind, values in errors.items():
            values.append(float((served - expected[kind][number, ids]).abs().mean()))
    return {kind: round(sum(values) / len(values), 5) for kind, values in errors.items()}


async def ask(url: str, artifact: str, document: Any, expected: Any) -> dict[str, Any]:
    async with ChatEndpoint(f"{url}/v1", artifact, KEY) as endpoint:
        report = await servercheck.check(endpoint, document)
        report["log_probability_error"] = await distances(endpoint, document, expected)
        # Negative controls: a request without its tools, and an end token that is none.
        without = {
            **document,
            "cases": [{**c, "tools": []} for c in document["cases"] if c["tools"]],
        }
        other = {**without, "cases": [], "stops": {"a": 1000}}
        other["cases"] = document["cases"][:1]
        report["controls"] = {
            "missing_tools_found": len((await servercheck.check(endpoint, without))["problems"]),
            "of": len(without["cases"]),
            "wrong_stop_found": any(
                "stop" in p for p in (await servercheck.check(endpoint, other))["problems"]
            ),
        }
    return report


def serve(folder: Path, artifact: str, directory: Path, port: int) -> dict[str, Any]:
    document = servercheck.load(Path("configs/export/prompts") / f"{folder.name}.json")
    expected = torch.load(folder / "expected.pt", weights_only=True)
    if directory.parent.name.endswith("-gguf"):  # the unscored bf16 file, only checked here
        sys.path.insert(0, "packages/export")
        from serve import llama_command
        from settings import load_config

        file = next(directory.glob("*.gguf"))
        command = llama_command(load_config(folder / "config.yaml"), artifact, file, port)
    else:
        command = [sys.executable, "packages/export/serve.py", "--config"]
        command += [str(folder / "config.yaml"), "--served-model-name", artifact]
        command += ["--directory", str(directory), "--port", str(port)]
        if not list(directory.glob("*.gguf")):
            share = os.environ.get("GPU_FRACTION", "0.6")
            media = json.dumps(NO_MEDIA.get(folder.name, NO_MEDIA[""]))
            command += ["--", *SMALL_CARD, "--gpu-memory-utilization", share]
            command += ["--limit-mm-per-prompt", media]
    url, started = f"http://127.0.0.1:{port}", time.monotonic()
    log = open(folder / f"{artifact}.log", "wb")
    # Jobs only get VLLM_API_KEY. serve.py has to hand it on, except where this script stands in.
    environment = {**os.environ, "VLLM_API_KEY": KEY}
    if command[0] != sys.executable:
        environment["LLAMA_API_KEY"] = KEY
    server = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
    try:
        wait(url, server)
        report: dict[str, Any] = {"ready_seconds": round(time.monotonic() - started, 1)}
        body = {"model": artifact, "messages": [{"role": "user", "content": "x"}]}
        refused = httpx.post(f"{url}/v1/chat/completions", json=body, timeout=30)
        report["status_without_key"] = refused.status_code
        before = server_activity(port, KEY)()
        report |= asyncio.run(ask(url, artifact, document, expected))
        time.sleep(1)
        report["activity"] = [before, server_activity(port, KEY)()]
        report["passed"] = (
            not report["problems"]
            and report["status_without_key"] == 401
            and report["controls"]["missing_tools_found"] == report["controls"]["of"]
            and report["controls"]["wrong_stop_found"]
            and report["activity"][1] is not None
            and report["activity"][1][1] > (before or (False, 0.0))[1]
            and directory.name in report["weights"]
        )
    except Exception as error:
        text = (folder / f"{artifact}.log").read_text("utf-8", "replace")
        report = {"passed": False, "error": f"{type(error).__name__}: {error}", "log": text[-1500:]}
    finally:
        server.terminate()
        try:
            server.wait(30)
        except subprocess.TimeoutExpired:
            server.kill()
    return report


def main(folder: Path, *wanted: str) -> None:
    builds = {
        path.parent.parent.name: path.parent for path in sorted(folder.glob("*/*/temper.json"))
    }
    names = wanted or tuple(builds)
    found = {}
    for number, name in enumerate(names):
        found[name] = serve(folder, name, builds[name], 8100 + number + os.getpid() % 500)
        print("RESULT " + json.dumps({name: found[name]}), flush=True)
    sys.exit(0 if all(row["passed"] for row in found.values()) else 1)


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
