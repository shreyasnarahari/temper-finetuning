"""Toy models through the real export tools. The evidence is in docs/results/m7.

In the parity environment, on a CPU:
    PYTHONPATH=tests:packages/export python tests/rehearse_export.py tolerance <output.json>
In the training image, with llama.cpp and a GPU:
    PYTHONPATH=tests:packages/export python tests/rehearse_export.py build <workspace> [model ...]
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
from exportkit import ROOT, config
from merge import capture, judge, load_weights, merge, prove, read_adapter, write_merged
from peft import LoraConfig, PeftModel, get_peft_model
from settings import load_config
from temper_train.scratch.lora import find_targets
from tinymodels import tiny

CONFIGS = {
    "gemma-4-31b": "gemma4_31b",
    "gemma-4-e4b": "gemma4_e4b",
    "ministral-3-14b": "ministral3_14b",
}
VOCABULARIES = {"gemma-4-31b": 262144, "gemma-4-e4b": 262144, "ministral-3-14b": 131072}
# llama.cpp takes shared keys from the last two layers before the shared ones, which must be a
# sliding and a full one, as in the real E4B.
LAYOUT = {"layer_types": [*["sliding_attention"] * 3, "full_attention"] * 2}
SMALL = {**LAYOUT, "global_head_dim": 32}
# Multiples of 256, or Q4_K would store the layers in another format.
WIDE = {
    **LAYOUT,
    "hidden_size": 256,
    "intermediate_size": 512,
    "head_dim": 64,
    "global_head_dim": 128,
    "hidden_size_per_layer_input": 32,
}
TOKENIZERS = Path.home() / ".cache" / "temper" / "tokenizers"


def write_parts(name: str, folder: Path, seed: int, size: float, sizes: Any, vocab: int) -> Any:
    """A toy base and an adapter with random weights, saved by the libraries themselves."""
    model = tiny(name, vocab, seed=seed, **sizes).to(torch.bfloat16)
    model.save_pretrained(folder / "base")
    (folder / "base" / "chat_template.jinja").write_text("", "utf-8")
    targets = [match.path for match in find_targets(model)]
    wrapped = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=targets))
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for key, parameter in wrapped.named_parameters():
            if ".lora_B." in key:
                parameter.copy_(size * torch.randn(parameter.shape, generator=generator))
    wrapped.save_pretrained(folder / "adapter")
    return generator


def tolerance(output: Path, seeds: int = 5) -> None:
    """How far a right merge and a doubled one are from the live adapter."""
    torch.set_num_threads(4)
    rows = []
    for name in CONFIGS:
        for size in (0.02, 0.05, 0.1, 0.2):
            found: dict[str, list[dict[str, Any]]] = {"right": [], "doubled": []}
            for seed in range(seeds):
                with tempfile.TemporaryDirectory() as scratch:
                    folder = Path(scratch)
                    generator = write_parts(name, folder, seed, size, SMALL, 400)
                    ids = torch.randint(3, 390, (6, 24), generator=generator).tolist()
                    for source, target in (("base", "right"), ("right", "doubled")):
                        (folder / target).mkdir()
                        write_merged(folder / source, folder / "adapter", folder / target)
                    model = load_weights(folder / "base", "cpu")
                    live = PeftModel.from_pretrained(model, folder / "adapter").eval()
                    with live.disable_adapter():
                        traces = {"base": capture(live, ids, 1, set())}
                    traces["model"] = capture(live, ids, 1, set())
                    for kind, verdicts in found.items():
                        trace = capture(load_weights(folder / kind, "cpu"), ids, 1, set())
                        verdicts.append(judge(traces, {"model": trace}, 0.6, tuple))
            for kind, verdicts in found.items():
                residuals = [v["residual"] for v in verdicts]
                applied = [v["applied"] for v in verdicts]
                rows.append(
                    {
                        "model": name,
                        "adapter_scale": size,
                        "merge": kind,
                        "merges": len(verdicts),
                        "residual": [round(min(residuals), 4), round(max(residuals), 4)],
                        "applied": [round(min(applied), 4), round(max(applied), 4)],
                    }
                )
    summary = {
        "right_residual_max": max(r["residual"][1] for r in rows if r["merge"] == "right"),
        "doubled_residual_min": min(r["residual"][0] for r in rows if r["merge"] == "doubled"),
        "limit": 0.6,
        "note": "The limit finds a missing adapter. The exact comparison finds a doubled one.",
    }
    document = {"what": "toy models with random weights, bf16 on a CPU", **summary, "rows": rows}
    output.write_text(json.dumps(document, indent=2) + "\n", "utf-8")
    print(json.dumps(summary))


def save_expected(name: str, folder: Path, merged: Path) -> None:
    """What transformers answers to the canonical prompts, with and without the adapter."""
    prompts = json.loads((ROOT / f"configs/export/prompts/{name}.json").read_text("utf-8"))
    ids = [case["ids"] for case in prompts["cases"]]
    found = {
        kind: capture(load_weights(path), ids, 1, set())["logits"].log_softmax(-1)
        for kind, path in (("merged", merged), ("base", folder / "base"))
    }
    torch.save(found, folder / "expected.pt")
    # The production config, with sizes that fit on a small card.
    toy = {"context": 2560, "gguf": {"slots": 2, "tokens": 8192}}
    toy["proof"] = {"prompts": 4, "new_tokens": 8}
    document = {**config(CONFIGS[name]).model_dump(mode="json"), **toy}
    (folder / "config.yaml").write_text(json.dumps(document), "utf-8")


def build(workspace: Path, *names: str) -> None:
    """Every build of these toys, or of all three, with the production code."""
    import quantize
    import to_gguf

    for name in names or tuple(CONFIGS):
        file, folder = CONFIGS[name], workspace / name
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        generator = write_parts(name, folder, 0, 0.05, WIDE, VOCABULARIES[name])
        for path in (TOKENIZERS / name).iterdir():
            if path.name != "config.json":
                shutil.copy(path, folder / "base" / path.name)
        settings = config(file)
        merged = merge(settings, folder / "base", folder / "adapter", folder)
        rows = [
            torch.randint(300, 20000, (64 + 8 * n,), generator=generator).tolist() for n in range(8)
        ]
        builds = [
            merged,
            *to_gguf.build(settings, merged, folder),
            quantize.fp8(settings, merged, folder),
            quantize.awq(settings, merged, rows, "toy", folder),
        ]
        report = {
            made.manifest["artifact"]: {
                "directory": made.directory.relative_to(workspace).as_posix(),
                "bytes": made.manifest["bytes"],
                **made.manifest["facts"],
            }
            for made in builds
        }
        save_expected(name, folder, merged.directory)
        parts = (folder / "base", folder / "adapter", merged, folder / "traces")
        proof = prove(load_config(folder / "config.yaml"), folder / "config.yaml", *parts)
        assert proof["status"] != "failed", proof
        report["proof"] = proof
        assert len(read_adapter(folder / "adapter")) == merged.manifest["facts"]["layers"]
        (folder / "builds.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
        print("RESULT " + json.dumps(report))


if __name__ == "__main__":
    {"tolerance": tolerance, "build": build}[sys.argv[1]](Path(sys.argv[2]), *sys.argv[3:])
