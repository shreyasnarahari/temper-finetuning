import hashlib
import json

import pytest
import yaml
from temper_engine.remote import LocalStore
from temper_eval import serving

REVISION = "a" * 40


def config(tmp_path, **changes):
    parent = {"run": "sft", "step": 7, "revision": REVISION, "adapter_sha256": "0" * 64} | changes
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump({"parent": parent, "adapter": {"rank": 32}}), "utf-8")
    return path


def checkpoint(tmp_path, weights=b"weights"):
    files = {"adapter_model.safetensors": weights, "adapter_config.json": b"{}"}
    listed = {name: {"sha256": hashlib.sha256(data).hexdigest()} for name, data in files.items()}
    store = LocalStore(tmp_path / "store", "sft")
    prefix = "checkpoints/step-000007"
    payload = {f"{prefix}/{name}": data for name, data in files.items()}
    payload[f"{prefix}/manifest.json"] = json.dumps({"files": listed}).encode("utf-8")
    revision = store.commit(payload, "x", None)
    return store, revision, listed["adapter_model.safetensors"]["sha256"]


def test_only_the_pinned_bytes_are_served(tmp_path):
    store, revision, digest = checkpoint(tmp_path)
    parent = {"run": "sft", "step": 7, "revision": revision, "adapter_sha256": digest}
    directory = serving.fetch(parent, store, tmp_path / "out")
    assert directory.name == f"sft@{revision}", "clients read the identity from this name"
    assert (directory / "adapter_model.safetensors").read_bytes() == b"weights"
    with pytest.raises(serving.ServingError, match="not the pinned one"):
        serving.fetch(parent | {"adapter_sha256": "0" * 64}, store, tmp_path / "out")
    damaged = {"checkpoints/step-000007/adapter_config.json": b"changed"}
    parent["revision"] = store.commit(damaged, "y", revision)
    with pytest.raises(serving.ServingError, match="does not match its manifest"):
        serving.fetch(parent, store, tmp_path / "out")


def test_an_open_pin_stops_before_the_server_starts(tmp_path):
    parent, rank = serving.read_pins(config(tmp_path))
    assert parent["step"] == 7 and rank == 32
    for name in ("step", "revision", "adapter_sha256"):
        with pytest.raises(serving.ServingError, match=rf"parent\.{name}"):
            serving.read_pins(config(tmp_path, **{name: None}))


def test_the_base_cannot_be_asked_by_accident(tmp_path):
    found = serving.command(["vllm", "serve", "org/base"], "sft-x", tmp_path / "sft@1", 32)
    assert found[found.index("--served-model-name") + 1] == "sft-x-base"
    module = json.loads(found[found.index("--lora-modules") + 1])
    assert module == {"name": "sft-x", "path": str(tmp_path / "sft@1")}
    assert found[-2:] == ["--max-lora-rank", "32"]
    with pytest.raises(serving.ServingError, match="name the adapter before"):
        serving.command(["vllm", "serve", "b", "--served-model-name", "x"], "y", tmp_path, 8)


def test_the_store_comes_from_the_environment(tmp_path):
    found = serving.open_run("sft", {"TEMPER_STORE_DIR": str(tmp_path)})
    assert isinstance(found, LocalStore)
    with pytest.raises(serving.ServingError, match="TEMPER_CKPT_REPO"):
        serving.open_run("sft", {})
