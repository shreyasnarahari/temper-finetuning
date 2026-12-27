"""Read weight files without loading them: safetensors and GGUF headers."""

import json
import re
import struct
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from artifacts import BuildError

# Vision and audio towers reuse the projection names. The same rule as in temper_train.scratch.lora,
# which the serving image does not have.
FROZEN = re.compile(r"(^|\.)(vision|audio|visual|multi_modal|embed_vision|embed_audio)")


@dataclass(frozen=True)
class Tensor:
    file: str
    dtype: str
    shape: tuple[int, ...]
    start: int  # absolute position in the file
    size: int


def read_safetensors(path: Path) -> dict[str, Tensor]:
    with open(path, "rb") as handle:
        prefix = handle.read(8)
        if len(prefix) < 8:
            raise BuildError(f"{path} is not a safetensors file")
        length = struct.unpack("<Q", prefix)[0]
        try:
            header = json.loads(handle.read(length))
        except ValueError:
            raise BuildError(f"{path} has a broken header") from None
    header.pop("__metadata__", None)
    found = {}
    for name, entry in header.items():
        first, last = entry["data_offsets"]
        shape = tuple(entry["shape"])
        found[name] = Tensor(path.name, entry["dtype"], shape, 8 + length + first, last - first)
    end = max((t.start + t.size for t in found.values()), default=0)
    if path.stat().st_size != end:
        raise BuildError(f"{path} is cut off or has extra bytes")
    return found


def read_model(directory: Path) -> dict[str, Tensor]:
    """Every tensor of a sharded or single-file model. A missing shard is an error."""
    index = directory / "model.safetensors.index.json"
    if not index.exists():
        return read_safetensors(directory / "model.safetensors")
    listed = json.loads(index.read_text("utf-8"))["weight_map"]
    found: dict[str, Tensor] = {}
    for name in sorted(set(listed.values())):
        if not (directory / name).exists():
            raise BuildError(f"{name} is listed in the index but missing")
        found |= read_safetensors(directory / name)
    if {name: tensor.file for name, tensor in found.items()} != listed:
        raise BuildError(f"{directory}: the index does not describe the shards")
    return found


# GGUF

_SCALARS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}
_STRING, _ARRAY = 8, 9
_TYPES = {0: "F32", 1: "F16", 6: "Q5_0", 8: "Q8_0", 12: "Q4_K", 14: "Q6_K", 30: "BF16"}


@dataclass(frozen=True)
class Gguf:
    metadata: dict[str, Any]
    tensors: dict[str, str]  # name to storage type

    @property
    def types(self) -> dict[str, int]:
        return dict(sorted(Counter(self.tensors.values()).items()))


def _unpack(handle: BinaryIO, code: str) -> Any:
    return struct.unpack(f"<{code}", handle.read(struct.calcsize(f"<{code}")))[0]


def _string(handle: BinaryIO) -> str:
    return handle.read(_unpack(handle, "Q")).decode("utf-8", "replace")


def _value(handle: BinaryIO, kind: int) -> Any:
    if kind == _STRING:
        return _string(handle)
    if kind == _ARRAY:
        inner, count = _unpack(handle, "I"), _unpack(handle, "Q")
        return [_value(handle, inner) for _ in range(count)]
    return _unpack(handle, _SCALARS[kind])


def read_gguf(path: Path) -> Gguf:
    """Our own reader, so that the converter is not checked with its own code."""
    try:
        with open(path, "rb") as handle:
            if handle.read(4) != b"GGUF" or _unpack(handle, "I") != 3:
                raise BuildError(f"{path} is not a GGUF version 3 file")
            tensors, entries = _unpack(handle, "Q"), _unpack(handle, "Q")
            metadata = {}
            for _ in range(entries):
                name = _string(handle)
                metadata[name] = _value(handle, _unpack(handle, "I"))
            types = {}
            for _ in range(tensors):
                name = _string(handle)
                for _ in range(_unpack(handle, "I")):
                    _unpack(handle, "Q")
                kind = _unpack(handle, "I")
                types[name] = _TYPES.get(kind, f"type-{kind}")
                _unpack(handle, "Q")
    except (struct.error, KeyError):
        raise BuildError(f"{path} has a broken header") from None
    return Gguf(metadata, types)


# What the weights are really stored as

QUANTIZED = {"F8_E4M3": "fp8", "I32": "awq"}
PROJECTION = re.compile(
    r"(?:^|\.)layers\.\d+\.(?:self_attn|mlp)\.(?:[qkvo]|gate|up|down)_proj\.(weight|weight_packed)$"
)
_GGUF_PROJECTION = re.compile(r"^blk\.\d+\.(attn_(q|k|v|output)|ffn_(gate|up|down))\.weight$")


def projections(tensors: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """The language model's layers that get quantized, by tensor name."""
    return {
        name: tensor
        for name, tensor in tensors.items()
        if PROJECTION.search(name) and not FROZEN.search(name)
    }


def stored_precision(directory: Path) -> str:
    """Read from the weights themselves, so that a server cannot be given the wrong ones."""
    if files := sorted(directory.glob("*.gguf")):
        found = read_gguf(files[0]).tensors
        types = Counter(kind for name, kind in found.items() if _GGUF_PROJECTION.match(name))
        names = {"BF16": "bf16", "Q8_0": "q8_0", "Q4_K": "q4_k_m"}
        kind = types.most_common(1)[0][0] if types else "nothing"
        if kind not in names:
            raise BuildError(f"{files[0].name} stores its layers as {kind}")
        return names[kind]
    kinds = {QUANTIZED.get(t.dtype, t.dtype) for t in projections(read_model(directory)).values()}
    config = json.loads((directory / "config.json").read_text("utf-8"))
    declared = "quantization_config" in config
    if kinds == {"BF16"} and not declared:
        return "bf16"
    if len(kinds) == 1 and kinds <= set(QUANTIZED.values()) and declared:
        return kinds.pop()
    raise BuildError(f"{directory} mixes {sorted(kinds)}, quantization declared: {declared}")
