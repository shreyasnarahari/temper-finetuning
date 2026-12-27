"""Headers of GGUF and safetensors files, written here byte by byte."""

import json
import struct

import pytest
import torch
from artifacts import BuildError
from safetensors.torch import save_file
from to_gguf import check_gguf, installed
from weights import read_gguf, stored_precision

TYPES = {"F32": 0, "Q8_0": 8, "Q4_K": 12, "Q6_K": 14, "BF16": 30, "Q2_K": 10}
LAYER = "model.language_model.layers.0.mlp.up_proj"


def text(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def write_gguf(path, tensors, **metadata):
    values = {
        "general.architecture": "gemma4",
        "gemma4.block_count": 1,
        "tokenizer.chat_template": "TEMPLATE",
        "tokenizer.ggml.tokens": ["<bos>", "<turn|>", "<|tool_response>"],
        **metadata,
    }
    body = b""
    for name, value in values.items():
        body += text(name)
        if isinstance(value, list):
            body += struct.pack("<IIQ", 9, 8, len(value)) + b"".join(map(text, value))
        elif isinstance(value, str):
            body += struct.pack("<I", 8) + text(value)
        else:
            body += struct.pack("<II", 4, value)
    for name, kind in tensors.items():
        body += text(name) + struct.pack("<IQQIQ", 2, 4, 4, TYPES[kind], 0)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(values)) + body)
    return path


def layers(kind):
    return {
        "blk.0.attn_q.weight": kind,
        "blk.0.ffn_up.weight": kind,
        "blk.0.attn_norm.weight": "F32",
        "token_embd.weight": "Q8_0",
    }


@pytest.fixture
def merged(tmp_path):
    folder = tmp_path / "merged"
    folder.mkdir()
    config = {"text_config": {"vocab_size": 3, "num_hidden_layers": 1}}
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "chat_template.jinja").write_text("TEMPLATE")
    return folder


def test_a_good_file_is_described(tmp_path, merged):
    found = read_gguf(write_gguf(tmp_path / "x.gguf", layers("Q4_K")))
    facts = check_gguf(found, merged, "q4_k_m", "gemma4")
    assert facts["tensor_types"] == {"F32": 1, "Q4_K": 2, "Q8_0": 1}


@pytest.mark.parametrize(
    ("tensors", "metadata", "problem"),
    [
        (layers("Q4_K"), {"tokenizer.chat_template": "OTHER"}, "another chat template"),
        (layers("Q4_K"), {"tokenizer.ggml.tokens": ["<bos>", "x", "y"]}, "no token <turn|>"),
        (layers("Q4_K"), {"tokenizer.ggml.tokens": ["<turn|>", "<|tool_response>"]}, "2 tokens"),
        (layers("Q4_K"), {"gemma4.block_count": 2}, "number of layers"),
        (layers("BF16"), {}, "2 projections stored otherwise"),
        (layers("Q4_K") | {"output.weight": "Q2_K"}, {}, "type-10"),
    ],
    ids=["template", "end token", "vocabulary", "layers", "not quantized", "odd storage"],
)
def test_a_wrong_file_is_refused(tmp_path, merged, tensors, metadata, problem):
    found = read_gguf(write_gguf(tmp_path / "x.gguf", tensors, **metadata))
    with pytest.raises(BuildError, match=problem.replace("|", r"\|")):
        check_gguf(found, merged, "q4_k_m", "gemma4")


def test_broken_files_are_refused(tmp_path):
    path = write_gguf(tmp_path / "x.gguf", layers("Q4_K"))
    path.write_bytes(path.read_bytes()[:60])
    with pytest.raises(BuildError, match="broken header"):
        read_gguf(path)
    path.write_bytes(b"nothing")
    with pytest.raises(BuildError, match="not a GGUF"):
        read_gguf(path)


@pytest.mark.parametrize(
    ("kind", "expected"), [("BF16", "bf16"), ("Q8_0", "q8_0"), ("Q4_K", "q4_k_m")]
)
def test_the_precision_is_read_from_the_tensors(tmp_path, kind, expected):
    write_gguf(tmp_path / "called-q4.gguf", layers(kind))
    assert stored_precision(tmp_path) == expected


@pytest.mark.parametrize(
    ("tensors", "declared", "expected"),
    [
        ({f"{LAYER}.weight": torch.bfloat16}, False, "bf16"),
        ({f"{LAYER}.weight": torch.float8_e4m3fn}, True, "fp8"),
        ({f"{LAYER}.weight_packed": torch.int32}, True, "awq"),
        # The parent under the name of its copy, and a copy with one layer left out.
        ({f"{LAYER}.weight": torch.bfloat16}, True, None),
        ({f"{LAYER}.weight": torch.float8_e4m3fn}, False, None),
        (
            {
                f"{LAYER}.weight": torch.float8_e4m3fn,
                LAYER.replace("up", "down") + ".weight": torch.bfloat16,
            },
            True,
            None,
        ),
    ],
    ids=["bf16", "fp8", "awq", "parent", "undeclared", "partial"],
)
def test_a_config_cannot_claim_another_precision(tmp_path, tensors, declared, expected):
    save_file(
        {n: torch.zeros(2, 2, dtype=t) for n, t in tensors.items()}, tmp_path / "model.safetensors"
    )
    config = {"quantization_config": {}} if declared else {}
    (tmp_path / "config.json").write_text(json.dumps(config))
    if expected:
        assert stored_precision(tmp_path) == expected
    else:
        with pytest.raises(BuildError, match="mixes"):
            stored_precision(tmp_path)


def test_another_llama_cpp_is_refused(tmp_path, monkeypatch):
    from exportkit import ROOT, config

    monkeypatch.chdir(ROOT)
    with pytest.raises(BuildError, match="not installed"):
        installed(config(), tmp_path)
    (tmp_path / "installed.json").write_text('{"tag": "b1", "commit": "x"}')
    with pytest.raises(BuildError, match=r"holds llama\.cpp b1"):
        installed(config(), tmp_path)
