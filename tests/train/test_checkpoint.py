"""Commit, verification, retention and concurrency rules, on both store implementations."""

import json

import httpx
import pytest
from fake_hub import FakeHub, http_error
from temper_train.checkpoint import (
    MANIFEST,
    CheckpointWriter,
    ConflictingCheckpointError,
    NoRecoveryPointError,
    Position,
    complete_steps,
    restore_latest,
    step_dir,
)
from temper_train.identity import IncompatibleRunError
from temper_train.store import HubStore, LocalStore, StaleWriterError, StoreError

IDENTITY = {"lr": 0.02, "tokenizer": "tok@1", "data": {"sha256": "aa"}, "effective_batch": 16}
RNG = ["training_state/rng.bin"]


@pytest.fixture(params=["local", "hub"])
def open_store(request, tmp_path):
    """Returns a function that opens a new handle on the same run branch."""
    if request.param == "local":
        return lambda: LocalStore(tmp_path / "store", "r1")
    hub = FakeHub()
    return lambda: HubStore("example/temper-ckpt", "r1", api=hub)


@pytest.fixture
def payload(tmp_path):
    def build(name: str, weights: bytes = b"weights"):
        directory = tmp_path / name
        (directory / "adapter").mkdir(parents=True)
        (directory / "training_state").mkdir()
        (directory / "adapter" / "adapter.bin").write_bytes(weights)
        (directory / "training_state" / "optimizer.bin").write_bytes(b"momentum")
        (directory / "training_state" / "rng.bin").write_bytes(b"state")
        return directory

    return build


def writer(store, attempt="a1", **options):
    return CheckpointWriter(store, attempt_id=attempt, identity=IDENTITY, **options)


def at(step):
    return Position(step, step * 16 % 100, step * 16 // 100)


def test_round_trip_records_position_and_digests(open_store, payload, tmp_path):
    assert restore_latest(open_store(), tmp_path / "out", IDENTITY) is None
    writer(open_store()).save(payload("p"), at(30), RNG)
    restored = restore_latest(open_store(), tmp_path / "out", IDENTITY)
    assert restored.step == 30
    assert restored.manifest["next_input_offset"] == 80
    assert restored.manifest["epoch"] == 4
    assert restored.manifest["rng_files"] == RNG
    assert restored.manifest["attempt_id"] == "a1"
    assert set(restored.manifest["files"]) == {
        "adapter/adapter.bin",
        "training_state/optimizer.bin",
        "training_state/rng.bin",
    }
    assert (restored.directory / "adapter" / "adapter.bin").read_bytes() == b"weights"


def test_partial_upload_is_ignored(open_store, payload, tmp_path):
    writer(open_store()).save(payload("p1"), at(30), RNG)

    broken = open_store()
    commit, calls = broken.commit, []

    def fail_on_manifest(add, *args, **kwargs):
        calls.append(sorted(add))
        if any(path.endswith(MANIFEST) for path in add):
            raise httpx.ConnectError("network lost")
        return commit(add, *args, **kwargs)

    broken.commit = fail_on_manifest
    with pytest.raises(httpx.ConnectError):
        writer(broken).save(payload("p2", b"later"), at(40), RNG)
    assert len(calls) == 2, "the payload must land before the manifest is attempted"

    store = open_store()
    assert store.list_files(step_dir(40) + "/"), "the interrupted payload is on the branch"
    assert complete_steps(store) == [30]
    assert restore_latest(store, tmp_path / "out", IDENTITY).step == 30
    # The next attempt reaches the same step again and completes it.
    writer(open_store(), "a2").save(payload("p3", b"later"), at(40), RNG)
    assert restore_latest(open_store(), tmp_path / "out", IDENTITY).step == 40


@pytest.mark.parametrize("damage", [b"momentuM", b"short"])
def test_corrupt_latest_falls_back_and_can_be_replaced(open_store, payload, tmp_path, damage):
    first = writer(open_store())
    first.save(payload("p1"), at(30), RNG)
    first.save(payload("p2", b"later"), at(40), RNG)
    store = open_store()
    broken = f"{step_dir(40)}/training_state/optimizer.bin"
    store.commit({broken: damage}, "damage", store.head())

    restored = restore_latest(open_store(), tmp_path / "out", IDENTITY)
    assert restored.step == 30
    assert "optimizer.bin" in restored.rejected[40]

    writer(open_store(), "a2", restored=restored).save(payload("p3", b"later"), at(40), RNG)
    again = restore_latest(open_store(), tmp_path / "out2", IDENTITY)
    assert (again.step, again.rejected) == (40, {})


def test_no_valid_checkpoint_stops_a_known_run(open_store, payload, tmp_path):
    writer(open_store()).save(payload("p1"), at(30), RNG)
    store = open_store()
    store.commit({f"{step_dir(30)}/adapter/adapter.bin": b"x"}, "damage", store.head())
    with pytest.raises(NoRecoveryPointError, match="rejected steps"):
        restore_latest(open_store(), tmp_path / "out", IDENTITY)


def test_training_without_a_checkpoint_cannot_restart_silently(open_store, tmp_path):
    writer(open_store()).begin(0)
    with pytest.raises(NoRecoveryPointError, match="a1"):
        restore_latest(open_store(), tmp_path / "out", IDENTITY)


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"lr": 0.01}, "lr"),
        ({"tokenizer": "tok@2"}, "tokenizer"),
        ({"data": {"sha256": "bb"}}, "data.sha256"),
        ({"effective_batch": 32}, "effective_batch"),
    ],
)
def test_changed_training_settings_reject_resume(open_store, payload, tmp_path, change, field):
    writer(open_store()).save(payload("p1"), at(30), RNG)
    with pytest.raises(IncompatibleRunError) as caught:
        restore_latest(open_store(), tmp_path / "out", {**IDENTITY, **change})
    assert list(caught.value.differences) == [field]
    assert field in str(caught.value)


def test_identical_content_is_acknowledged(open_store, payload):
    first = writer(open_store()).save(payload("p1"), at(30), RNG)
    second = writer(open_store(), "a2").save(payload("p2"), at(30), RNG)
    assert first == second


def test_conflicting_content_names_both_attempts(open_store, payload):
    writer(open_store()).save(payload("p1"), at(30), RNG)
    with pytest.raises(ConflictingCheckpointError, match=r"a1.*a2.*adapter/adapter\.bin"):
        writer(open_store(), "a2").save(payload("p2", b"other"), at(30), RNG)


def test_stale_writer_cannot_advance_the_branch(open_store, payload, tmp_path):
    writer(open_store()).save(payload("p1"), at(30), RNG)
    stale, current = writer(open_store(), "old"), writer(open_store(), "new")
    current.save(payload("p2", b"new"), at(40), RNG)
    head = open_store().head()
    with pytest.raises(StaleWriterError):
        stale.save(payload("p3", b"old"), at(50), RNG)
    assert open_store().head() == head
    assert restore_latest(open_store(), tmp_path / "out", IDENTITY).step == 40


def test_writer_built_on_an_old_restore_is_stale(open_store, payload, tmp_path):
    writer(open_store()).save(payload("p1"), at(30), RNG)
    restored = restore_latest(open_store(), tmp_path / "out", IDENTITY)
    writer(open_store(), "a2").save(payload("p2", b"x"), at(40), RNG)
    with pytest.raises(StaleWriterError):
        writer(open_store(), "a3", restored=restored).begin(30)


def test_two_first_writers_cannot_both_create_the_branch(open_store):
    one, two = writer(open_store(), "a1"), writer(open_store(), "a2")
    one.begin(0)
    with pytest.raises(StaleWriterError):
        two.begin(0)


def test_retention_keeps_two_and_pins_survive(open_store, payload, tmp_path):
    store = open_store()
    active = writer(store)
    pinned = active.save(payload("p1", b"one"), at(10), RNG)
    active.select("dev-best", 10, pinned)
    for index, step in enumerate((20, 30, 40)):
        active.save(payload(f"q{index}", f"w{step}".encode()), at(step), RNG)
    assert complete_steps(open_store()) == [30, 40]
    record = json.loads(open_store().read_bytes(f"selected/dev-best/{MANIFEST}"))
    assert record["revision"] == pinned
    path = f"{step_dir(10)}/adapter/adapter.bin"
    assert open_store().read_bytes(path, record["revision"]) == b"one"
    assert path not in open_store().list_files()


def test_missing_rng_state_is_rejected(open_store, payload):
    with pytest.raises(ValueError, match="RNG state files are missing"):
        writer(open_store()).save(payload("p"), at(30), ["training_state/absent.bin"])


def test_every_request_of_a_save_may_fail_once(payload, tmp_path):
    """One bad reply at any point used to end a paid run."""
    hub = FakeHub()
    methods = ("create_branch", "create_commit", "list_repo_refs", "list_repo_tree")
    methods += ("snapshot_download", "hf_hub_download")
    store = HubStore("example/temper-ckpt", "r1", api=hub, sleep=lambda seconds: None)
    active = writer(store)
    for step in (30, 40, 50):
        for method in methods:
            hub.faults.setdefault(method, []).append((http_error(502), step == 40))
        active.save(payload(f"p{step}", f"w{step}".encode()), at(step), RNG)
    assert complete_steps(store) == [40, 50]
    assert restore_latest(store, tmp_path / "out", IDENTITY).step == 50


def test_checkpoints_need_a_private_repository(monkeypatch):
    from temper_train import hub_ckpt

    hub = FakeHub()
    monkeypatch.delenv("TEMPER_STORE_DIR", raising=False)
    monkeypatch.setenv("TEMPER_CKPT_REPO", "example/temper-ckpt")
    monkeypatch.setattr("huggingface_hub.HfApi", lambda: hub)
    assert hub_ckpt.open_store("r1").head() is None
    hub.private = False
    with pytest.raises(StoreError, match="example/temper-ckpt is public"):
        hub_ckpt.open_store("r1")
