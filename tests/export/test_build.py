"""The whole job on small files: stored checkpoints, ancestry, merge, staging, pins, serving."""

import json

import build
import exportkit
import merge
import pytest
from artifacts import BuildError
from exportkit import ROOT, config, write_adapter, write_base
from serve import fetch, server_command
from temper_train.checkpoint import CheckpointWriter, Position
from temper_train.data.families import TextFamily, load_specs
from temper_train.store import LocalStore


def checkpoint(folder, run, stage, settings, parent, seed):
    """One finished step of a run, in the format that the trainers write."""
    directory = write_adapter(folder / run, seed=seed)
    (directory / "rng_state.pth").write_bytes(b"x")
    base = {**settings.base.model_dump(), "storage": "bf16"}
    spec = load_specs(ROOT / "configs/train/families.yaml")[settings.model]
    identity = {
        "stage": stage,
        "tokenizer": TextFamily(spec, ROOT).digests,
        "config": {"base": base, **({"parent": parent} if parent else {})},
    }
    store = LocalStore(folder / "store", run)
    writer = CheckpointWriter(store, attempt_id="a", identity=identity)
    revision = writer.save(directory, Position(7, 0, 0), ["rng_state.pth"])
    manifest = json.loads(store.read_bytes("checkpoints/step-000007/manifest.json"))
    digest = manifest["files"]["adapter_model.safetensors"]["sha256"]
    return {"run": run, "step": 7, "revision": revision, "adapter_sha256": digest}


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("TEMPER_STORE_DIR", str(tmp_path / "store"))
    settings = config()
    # LocalStore revisions have 32 characters. The config wants full commit IDs.
    numbers = iter(range(1, 999))
    monkeypatch.setattr("uuid.uuid4", lambda: _Hex(next(numbers)))
    sft = checkpoint(tmp_path, "sft-gemma4-e4b-r16", "sft", settings, None, 1)
    grpo = checkpoint(tmp_path, "grpo-gemma4-e4b", "grpo", settings, sft, 2)
    document = settings.model_dump(mode="json")
    for adapter, pin in zip(document["adapters"], (sft, grpo), strict=True):
        adapter |= pin
    base = write_base(tmp_path / "base")
    monkeypatch.setattr(merge, "fetch_base", lambda config: base)
    return config(adapters=document["adapters"]), tmp_path


class _Hex:
    def __init__(self, number):
        self.hex = f"{number:040x}"


def test_a_job_goes_from_checkpoints_to_a_served_build(job):
    settings, folder = job
    output = folder / "output"
    output.mkdir()
    (made,) = build.run(settings, folder / "x.yaml", ("merge",), folder / "work", output)
    assert made.manifest["artifact"] == "e4-bf16"
    assert "grpo/grpo-gemma4-e4b" in made.manifest["parents"], "only the last adapter is merged"
    assert not any("sft" in name for name in made.manifest["parents"])
    build.push([made], "org/private", output)
    pins = json.loads((output / "staged.json").read_text())
    assert pins["e4-bf16"]["parent_sha256"] == made.manifest["parents"]
    assert pins["e4-bf16"]["lineage"] == settings.lineage()
    served = fetch("e4-bf16", pins, folder / "served")
    assert server_command(settings, "e4-bf16", served.directory, 8000)[:2] == ["vllm", "serve"]
    # The same job again finds everything finished.
    (again,) = build.run(settings, folder / "x.yaml", ("merge",), folder / "work", output)
    assert again == made
    build.push([again], "org/private", output)
    assert json.loads((output / "staged.json").read_text()) == pins


def test_a_failed_proof_stops_before_any_conversion(job, monkeypatch):
    settings, folder = job
    monkeypatch.setattr(merge, "prove", lambda *a: {"status": "investigate"})
    steps = ("merge", "prove", "gguf", "quantize")
    with pytest.raises(BuildError, match="not proven: investigate"):
        build.run(settings, folder / "x.yaml", steps, folder / "work", folder)
    report = json.loads((folder / "merge-gemma-4-e4b.json").read_text())
    assert report["status"] == "investigate"
    assert [path.name for path in (folder / "work").iterdir() if path.name[:3] == "e4-"] == [
        "e4-bf16"
    ]


def test_a_checkpoint_of_another_run_is_refused(job):
    settings, folder = job
    adapters = [adapter.model_dump() for adapter in settings.adapters]
    adapters[1]["adapter_sha256"] = "0" * 64
    with pytest.raises(BuildError, match="not the pinned one"):
        merge.fetch_adapters(
            settings.model_validate({**settings.model_dump(), "adapters": adapters}), folder
        )


def test_only_the_needed_files_of_the_original_are_downloaded(monkeypatch, tmp_path):
    asked = {}

    def snapshot_download(repository, revision, allow_patterns):
        asked.update(repository=repository, revision=revision, patterns=allow_patterns)
        return str(tmp_path)

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    monkeypatch.setattr("temper_train.data.families.open_family", lambda spec, directory: None)
    settings = exportkit.config("ministral3_14b")
    merge.fetch_base(settings)
    assert asked["revision"] == settings.base.revision
    # The second copy in Mistral's format is 28 GB, and it holds the unmerged weights.
    assert not any(
        "consolidated" in pattern or pattern.startswith("*") for pattern in asked["patterns"]
    )


def test_staged_merge_cannot_inherit_new_checkpoint_pins(job):
    from publish import stage
    from register import entry

    settings, folder = job
    (made,) = build.run(settings, folder / "job.yaml", ("merge",), folder / "work", folder)
    pin = stage(made, "org/private", lambda text: [])
    pins = {"e4-bf16": pin}
    assert entry(settings, pins, folder).builds[0].sha256 == made.sha256
    for index, field, value in (
        (-1, "revision", "f" * 40),
        (-1, "adapter_sha256", "c" * 64),
        (0, "step", 88),
    ):
        document = settings.model_dump()
        document["adapters"][index][field] = value
        with pytest.raises(BuildError, match="another base or adapter"):
            entry(settings.model_validate(document), pins, folder)
    for parent in made.manifest["parents"]:
        broken = dict(made.manifest["parents"])
        del broken[parent]
        for changed in (broken, {**broken, parent: "0" * 64}):
            with pytest.raises(BuildError, match="parent checksums"):
                entry(settings, {"e4-bf16": {**pin, "parent_sha256": changed}}, folder)
