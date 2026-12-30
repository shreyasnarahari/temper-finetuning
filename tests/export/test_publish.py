"""Staging, tagging and an upload that is interrupted between the two."""

import json

import pytest
from artifacts import MANIFEST, BuildError, Recipe, make
from fake_hub import FakeHub
from publish import open_staging, record, scan, stage, staged_sha256, tag, upload, verify
from register import BuildNode
from serve import environment, fetch, server_command
from temper_engine.remote import HubStore, LocalStore, StoreError

NONE = lambda text: []  # noqa: E731


def built(folder, text="weights", **extra):
    def write(target):
        (target / "e4-q4.gguf").write_text(text)
        for name, content in extra.items():
            (target / name.replace("__", ".")).write_text(content)
        return {"seconds": 1}

    return make(Recipe("e4-q4", "q4_k_m", {"e4-bf16": "a" * 64}, {"text": text}), folder, write)


@pytest.fixture(params=["local", "hub"])
def store(request, tmp_path):
    if request.param == "local":
        return LocalStore(tmp_path / "store", "export-e4-q4")
    return HubStore("org/private", "export/e4-q4", FakeHub())


def test_staging_twice_makes_one_commit(store, tmp_path):
    build = built(tmp_path)
    first = upload(build, store, "stage")
    assert upload(build, store, "stage") == first == store.head()
    verify(store, first, build.sha256)
    other = built(tmp_path, "other weights")
    second = upload(other, store, "stage")
    assert second != first
    assert staged_sha256(store, first) == build.sha256, "the old revision stays readable"


def test_a_session_that_ends_before_the_tag_is_resumed(store, tmp_path):
    build = built(tmp_path)
    upload(build, store, "stage")
    # A new session knows only the build. It finds the commit, then tags it once.
    revision = upload(build, store, "stage")
    assert store.pinned("temper-v0.1") is None
    assert tag(store, "temper-v0.1", revision, build.sha256) == "tagged"
    assert store.pinned("temper-v0.1") == revision
    # The reply to the tag request was lost, so everything runs again.
    assert upload(build, store, "stage") == revision
    assert tag(store, "temper-v0.1", revision, build.sha256) == "already tagged"


def test_a_tag_is_never_moved_to_other_bytes(store, tmp_path):
    build, other = built(tmp_path), built(tmp_path, "repaired")
    tag(store, "temper-v0.1", upload(build, store, "a"), build.sha256)
    revision = upload(other, store, "b")
    with pytest.raises(BuildError, match="corrected version"):
        tag(store, "temper-v0.1", revision, other.sha256)
    assert tag(store, "temper-v0.1.1", revision, other.sha256) == "tagged"
    assert staged_sha256(store, "temper-v0.1") == build.sha256


def test_a_damaged_upload_is_not_tagged(store, tmp_path):
    build = built(tmp_path)
    revision = upload(build, store, "a")
    damaged = store.commit({"e4-q4.gguf": b"cut off"}, "x", revision)
    with pytest.raises(BuildError, match="does not match its checksum"):
        tag(store, "temper-v0.1", damaged, build.sha256)
    assert store.pinned("temper-v0.1") is None
    # Staging again repairs the branch.
    verify(store, upload(build, store, "a"), build.sha256)


@pytest.mark.parametrize(
    ("name", "text", "problem"),
    [
        ("optimizer.pt", "x", "is not a file that we publish"),
        ("trace.jsonl", "{}", "is not a file that we publish"),
        ("consolidated.safetensors", "x", "is not a file that we publish"),
        ("README.md", "key hf_" + "a" * 30, "shaped like a credential"),
        ("README.md", "built in /home/me/x", "mentions /home/me/x"),
        ("config.json", '{"p": "outputs/export/1"}', "mentions outputs/export/1"),
        ("README.md", "<think>secret plan</think>", "mentions <think>"),
        ("README.md", "a task from the test set", "quotes evaluation text from temper_test 7"),
    ],
)
def test_nothing_private_leaves(tmp_path, name, text, problem):
    (tmp_path / name).write_text(text)
    hits = lambda t: ["temper_test 7"] if "test set" in t else []  # noqa: E731
    assert problem in "; ".join(scan(tmp_path, hits))


def test_a_clean_build_passes_the_scan(tmp_path):
    build = built(tmp_path, README__md="# Card\n\nFine.\n", config__json="{}")
    assert scan(build.directory, NONE) == []


def test_a_staged_build_is_pinned_and_served_from_its_revision(tmp_path, monkeypatch):
    monkeypatch.setenv("TEMPER_STORE_DIR", str(tmp_path / "store"))
    build = built(tmp_path)
    pin = stage(build, "org/private", NONE)
    BuildNode(id="e4-q4", kind="build", model="m", precision="q4_k_m", **pin)
    path = tmp_path / "staged.json"
    path.write_text('{"e4-q8": {}}')
    record(path, "e4-q4", pin)
    pins = json.loads(path.read_text())
    assert set(pins) == {"e4-q4", "e4-q8"}
    found = fetch("e4-q4", pins, tmp_path / "served")
    assert found.directory.name == f"e4-q4@{pin['revision']}", "the server reports this path"
    assert found.sha256 == build.sha256
    with pytest.raises(BuildError, match="is not the released e4-q4"):
        fetch("e4-q4", {"e4-q4": {**pin, "sha256": "0" * 64}}, tmp_path / "served")
    with pytest.raises(BuildError, match="is not staged"):
        fetch("e4-awq", pins, tmp_path / "served")
    with pytest.raises(StoreError):
        fetch("e4-q4", {"e4-q4": {**pin, "revision": "f" * 40}}, tmp_path / "served")
    with pytest.raises(BuildError, match="e4-awq is unavailable: it does not load"):
        gone = {"status": "unavailable", "reason": "it does not load"}
        fetch("e4-awq", {"e4-awq": gone}, tmp_path / "served")


def test_an_interrupted_download_of_a_build_is_not_served(tmp_path, monkeypatch):
    monkeypatch.setenv("TEMPER_STORE_DIR", str(tmp_path / "store"))
    pin = stage(built(tmp_path), "org/private", NONE)
    download = LocalStore.download

    def cut(self, prefix, destination, revision=None):
        download(self, prefix, destination, revision)
        (destination / "e4-q4.gguf").unlink()
        raise ConnectionError("lost after the manifest had arrived")

    monkeypatch.setattr(LocalStore, "download", cut)
    with pytest.raises(ConnectionError):
        fetch("e4-q4", {"e4-q4": pin}, tmp_path / "served")
    monkeypatch.setattr(LocalStore, "download", download)
    assert fetch("e4-q4", {"e4-q4": pin}, tmp_path / "served").sha256 == pin["sha256"]


def test_a_public_repository_is_never_used_for_staging(tmp_path, monkeypatch):
    hub = FakeHub()
    hub.private = False
    monkeypatch.setattr("publish.HubStore", lambda repo, branch: HubStore(repo, branch, hub))
    with pytest.raises(StoreError, match="is public"):
        open_staging("org/x", "e4-q4")


# The server command


def test_the_wrong_weights_are_not_served(tmp_path):
    import exportkit
    from test_weights import layers, write_gguf

    config = exportkit.config()
    write_gguf(tmp_path / "e4-q4.gguf", layers("BF16"))
    with pytest.raises(BuildError, match="holds bf16 weights, e4-q4 should be q4_k_m"):
        server_command(config, "e4-q4", tmp_path, 8000)
    write_gguf(tmp_path / "e4-q4.gguf", layers("Q4_K"))
    command = server_command(config, "e4-q4", tmp_path, 8000)
    assert command[command.index("--alias") + 1] == "e4-q4"
    assert command[-4:] == ["--prompt-hints", "off", "--skip-chat-parsing", "--special"]
    assert "--metrics" in command
    (tmp_path / "e4-q4.gguf").unlink()
    base = exportkit.write_base(tmp_path / "base")
    with pytest.raises(BuildError, match="holds bf16 weights, e4-fp8 should be fp8"):
        server_command(config, "e4-fp8", base, 8000)
    gemma = server_command(config, "e4-bf16", base, 8000)
    assert gemma[-2:] == ["--chat-template-content-format", "string"]
    assert "--tokenizer-mode" not in gemma
    ministral = exportkit.config("ministral3_14b")
    assert "--tokenizer-mode" in server_command(ministral, "m14-bf16", base, 8000)


def test_llama_server_gets_the_key_under_its_own_name():
    assert environment({"VLLM_API_KEY": "k"}) == {"VLLM_API_KEY": "k", "LLAMA_API_KEY": "k"}
    assert environment({}) == {}


def test_manifests_are_staged_with_the_files(store, tmp_path):
    revision = upload(built(tmp_path), store, "a")
    assert MANIFEST in store.list_files("", revision)


@pytest.mark.parametrize("name", ["tokenizer.json", "tekken.json"])
def test_only_pinned_vocabulary_bytes_are_trusted(tmp_path, name, monkeypatch):
    from artifacts import file_sha256

    path = tmp_path / name
    path.write_text('{"Authorization": 43765}')
    pinned = file_sha256(path)
    monkeypatch.setattr("publish.vocabulary_hashes", lambda filename: {pinned})
    assert scan(tmp_path) == []
    (tmp_path / "config.json").write_bytes(path.read_bytes())
    assert "credential" in scan(tmp_path)[0]
    path.write_text('{"Authorization": 43766}')
    assert any(name in problem for problem in scan(tmp_path))


def test_hub_control_files_are_removed_but_other_extras_fail(store, tmp_path, monkeypatch):
    build = built(tmp_path)
    revision = upload(build, store, "a")
    original = store.download

    def download(prefix, target, revision):
        original(prefix, target, revision)
        (target / ".gitattributes").write_text("*.gguf filter=lfs")
        metadata = target / ".cache/huggingface/download"
        metadata.mkdir(parents=True)
        (metadata / "weights.metadata").write_text("metadata")

    monkeypatch.setattr(store, "download", download)
    monkeypatch.setattr("publish.open_staging", lambda *args: store)
    pin = stage(build, "org/private", NONE)
    assert pin["revision"] == revision
    pins = {"e4-q4": pin}
    clean = fetch("e4-q4", pins, tmp_path / "served")
    assert clean.sha256 == build.sha256
    (clean.directory / ".cache/other").write_text("unexpected")
    with pytest.raises(BuildError, match="not in the manifest"):
        fetch("e4-q4", pins, tmp_path / "served")


def test_rejected_release_does_not_change_main(store, tmp_path):
    from publish import publish

    first = built(tmp_path, README__md="card")
    revised = built(tmp_path / "changed", README__md="revised card")
    original = publish(first, "org/public", "v1", NONE, store)
    with pytest.raises(BuildError, match="corrected version"):
        publish(revised, "org/public", "v1", NONE, store)
    assert store.head() == store.pinned("v1") == original["revision"]
    newer = publish(revised, "org/public", "v2", NONE, store)
    assert publish(first, "org/public", "v1", NONE, store)["state"] == "already tagged"
    assert store.head() == newer["revision"]
