"""Image qualification probe. Runs on a GPU when one is visible and on CPU otherwise."""

import tempfile
from importlib import metadata
from pathlib import Path
from typing import Any

PACKAGES = (
    "torch",
    "transformers",
    "trl",
    "peft",
    "datasets",
    "accelerate",
    "bitsandbytes",
    "unsloth",
    "unsloth-zoo",
    "huggingface-hub",
    "wandb",
)


def _versions() -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def _adapter_round_trip(device: str) -> bool:
    import torch

    from .smoke import SmokeConfig, SmokeTrainer

    config = SmokeConfig(steps=4)
    first = SmokeTrainer(config, device)
    first.update()
    with tempfile.TemporaryDirectory() as scratch:
        first.save(Path(scratch) / "ckpt")
        expected = first.update()
        second = SmokeTrainer(config, device)
        second.load(Path(scratch) / "ckpt")
        actual = second.update()
    return actual == expected and torch.equal(first.model.lora_b, second.model.lora_b)


def _tiny_generation(device: str) -> int:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=None,
        pad_token_id=0,
    )
    model = LlamaForCausalLM(config).to(device).eval()
    prompt = torch.tensor([[1, 5, 9]], device=device)
    output = model.generate(prompt, max_new_tokens=8, do_sample=False)
    return int(output.shape[1] - prompt.shape[1])


def run_probe() -> dict[str, Any]:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3)
    checks: dict[str, Any] = {"tensor_product": (x @ x.T).tolist() == [[5.0, 14.0], [14.0, 50.0]]}
    checks["adapter_round_trip"] = _adapter_round_trip(device)
    versions = _versions()
    if versions["transformers"]:
        checks["generated_tokens"] = _tiny_generation(device)
    report: dict[str, Any] = {
        "device": device,
        "versions": versions,
        "cuda_runtime": torch.version.cuda,
        "checks": checks,
    }
    if device == "cuda":
        report["gpu"] = torch.cuda.get_device_name()
        report["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
    report["passed"] = all(bool(value) for value in checks.values())
    return report
