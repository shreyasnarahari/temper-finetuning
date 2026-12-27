import asyncio
import json
import sqlite3
from pathlib import Path

import pytest
import yaml

pytest.importorskip("langgraph", reason="needs the engine group")

from enginekit import ROOT, campaign, evaluation, opened, play, served, six_attempts
from fake_hub import FakeHub
from pydantic import ValidationError
from temper_engine.campaign import evaluation_for, teacher_sampler, write_sheet
from temper_engine.config import (
    ConfigError,
    filesystem_of,
    load_campaign,
    store_directory,
)
from temper_engine.remote import HubStore, LocalStore, StoreError
from temper_engine.snapshots import SnapshotError, push, restore
from temper_engine.store import (
    GRAPH_FILE,
    LEDGER_FILE,
    BatchResult,
    Key,
    Ledger,
    LedgerError,
    single_writer,
)
from temper_sandbox.core.episode import run_attempt
from temper_sandbox.core.scripted import ScriptedPolicy
from temper_sandbox.domains import TRAINING_DOMAINS, load_domain

OPS = load_domain("ops")
KEY = Key("ops/flag_value/101", "m", 0)


def envelope(turns=None):
    turns = turns or OPS.compiled("flag_value", 101).golden
    task = OPS.task("flag_value", 101, "train")
    return asyncio.run(run_attempt(task, OPS, ScriptedPolicy.of(OPS, turns), model_id="m"))


@pytest.fixture
def ledger(tmp_path):
    found = Ledger(tmp_path / LEDGER_FILE, "c", {"a": 1})
    yield found
    found.close()


# Ledger


def test_an_attempt_is_stored_once_and_a_second_answer_is_set_aside(ledger):
    first, other = envelope(), envelope(("No idea.",))
    assert ledger.record_attempt(KEY, first, 0.3, 1) is True
    assert ledger.record_attempt(KEY, first, 0.3, 1) is False
    assert ledger.usage()["conflicting_payloads"] == 0
    assert ledger.record_attempt(KEY, other, 0.3, 1) is False
    assert ledger.attempt(KEY) == first
    assert ledger.usage()["conflicting_payloads"] == 1


@pytest.mark.parametrize("change", ["UPDATE attempts SET seed = 2", "DELETE FROM attempts"])
def test_attempts_cannot_be_changed(ledger, change):
    ledger.record_attempt(KEY, envelope(), 0.3, 1)
    with pytest.raises(sqlite3.IntegrityError, match="attempt records are never"):
        ledger._db.execute(change)


def test_a_changed_configuration_needs_a_new_campaign(tmp_path, ledger):
    Ledger(ledger.path, "c", {"a": 1}).close()
    with pytest.raises(LedgerError, match=r"these inputs changed: a, b\."):
        Ledger(ledger.path, "c", {"a": 2, "b": {"c": 1}})


def test_batches_commit_in_order_and_once(ledger):
    for sequence in (1, 2):
        document = {"batch_id": f"b{sequence}", "sequence": sequence, "teacher": "p", "work": []}
        ledger.save_proposal(document)
    with pytest.raises(LedgerError, match="cannot follow 0 commits"):
        ledger.commit(BatchResult("b2", 2))
    result = BatchResult("b1", 1, summary={"accepted": 0})
    assert ledger.commit(result) is True
    assert ledger.commit(result) is False
    assert ledger.commits() == 1


def test_a_failed_commit_leaves_nothing_behind(ledger):
    ledger.save_proposal({"batch_id": "b1", "sequence": 1, "teacher": "p", "work": []})
    broken = BatchResult("b1", 1, accepted=[(1, "unknown")], summary={"accepted": 1})
    with pytest.raises(sqlite3.IntegrityError):
        ledger.commit(broken)
    assert (ledger.commits(), ledger.accepted()) == (0, [])


def test_only_one_process_may_write(tmp_path):
    with (
        single_writer(tmp_path),
        pytest.raises(LedgerError, match="another process"),
        single_writer(tmp_path),
    ):
        pass
    with single_writer(tmp_path):
        pass


# Snapshots


def remote(tmp_path, kind):
    if kind == "local":
        return LocalStore(tmp_path / "remote", "campaign")
    return HubStore("someone/temper-data", "campaign/test", api=FakeHub(), repo_type="dataset")


@pytest.mark.parametrize("kind", ["local", "hub"])
def test_a_snapshot_continues_somewhere_else(tmp_path, kind):
    store = remote(tmp_path, kind)
    _, control = play(campaign(), tmp_path / "control")
    paused, _ = play(campaign(), tmp_path / "old", remote=store, max_batches=1)
    assert paused.status == "paused"

    digest = json.loads(store.read_bytes("snapshots/000001/manifest.json"))["campaign_digest"]
    found = restore(store, tmp_path / "new", digest)
    assert (found["number"], found["watermark"]["batches"], found["skipped"]) == (1, 1, {})
    outcome, finished = play(campaign(), tmp_path / "new")
    assert (outcome.status, finished) == ("complete", control)


def test_a_damaged_upload_falls_back_to_the_one_before(tmp_path):
    store = remote(tmp_path, "local")
    play(campaign(), tmp_path / "work", remote=store, max_batches=1)
    manifest = store.read_bytes("snapshots/000001/manifest.json")
    digest = json.loads(manifest)["campaign_digest"]
    for number, (name, data) in enumerate([(LEDGER_FILE, b"torn"), (GRAPH_FILE, None)], 2):
        push(tmp_path / "work", store, digest)
        path = f"snapshots/{number:06d}/{name}"
        store.commit({path: data} if data else {}, "damage", store.head(), [] if data else [path])
    found = restore(store, tmp_path / "new", digest)
    assert found["number"] == 1
    assert found["skipped"]["000002"] == "ledger.sqlite does not match its checksum"
    assert found["skipped"]["000003"].startswith("FileNotFoundError")


def test_a_failed_upload_does_not_stop_a_paid_run(tmp_path):
    class Flaky(LocalStore):
        down = 2

        def commit(self, *arguments, **options):
            if self.down:
                self.down -= 1
                raise ConnectionError("hub is away")
            return super().commit(*arguments, **options)

    store, ticks = Flaky(tmp_path / "remote", "campaign"), iter(range(0, 10**9, 1000))

    def look(run):
        return run.failed_uploads, run.engine.ledger.commits()

    options = {"remote": store, "clock": lambda: float(next(ticks))}
    outcome, (failed, commits) = play(campaign(), tmp_path / "work", look, **options)
    assert outcome.status == "complete"
    assert failed == ["ConnectionError: hub is away"] * 2
    newest = store.list_files("snapshots/")[-1]
    assert json.loads(store.read_bytes(newest))["watermark"]["batches"] == commits


def test_old_snapshots_are_dropped(tmp_path):
    store = remote(tmp_path, "local")
    play(campaign(), tmp_path / "work", max_batches=1)
    for _ in range(5):
        push(tmp_path / "work", store, "d")
    folders = {path.split("/")[1] for path in store.list_files("snapshots/")}
    assert folders == {"000003", "000004", "000005"}


def test_restore_takes_the_campaign_writer_lock(tmp_path):
    store = remote(tmp_path, "local")
    play(campaign(), tmp_path / "work", remote=store, max_batches=1)
    push(
        tmp_path / "work",
        store,
        json.loads(store.read_bytes("snapshots/000001/manifest.json"))["campaign_digest"],
    )
    target = tmp_path / "new"
    target.mkdir()
    with single_writer(target), pytest.raises(LedgerError, match="another process"):
        restore(store, target, "d")


def test_restore_refuses_to_overwrite_or_mix(tmp_path):
    store = remote(tmp_path, "local")
    play(campaign(), tmp_path / "work", max_batches=1)
    push(tmp_path / "work", store, "d")
    with pytest.raises(SnapshotError, match=r"already holds ledger\.sqlite"):
        restore(store, tmp_path / "work", "d")
    with pytest.raises(SnapshotError, match="another campaign"):
        restore(store, tmp_path / "new", "other")
    with pytest.raises(SnapshotError, match="no valid snapshot"):
        restore(LocalStore(tmp_path / "empty", "x"), tmp_path / "new", "d")


def test_a_ledger_older_than_its_graph_is_refused(tmp_path):
    play(campaign(), tmp_path / "work", max_batches=1)
    old = (tmp_path / "work" / LEDGER_FILE).read_bytes()
    play(campaign(), tmp_path / "work")
    (tmp_path / "work" / LEDGER_FILE).write_bytes(old)
    with pytest.raises(LedgerError, match="restore both files from the same snapshot"):
        play(campaign(), tmp_path / "work")


def test_private_rows_need_a_private_repository():
    hub = FakeHub()
    store = HubStore("someone/temper-data", "campaign/test", api=hub, repo_type="dataset")
    store.require_private()
    hub.private = False
    with pytest.raises(StoreError, match="is public"):
        store.require_private()


# Configuration


def test_the_production_campaign_is_pinned_and_waits_for_the_frozen_suite():
    config = load_campaign(ROOT / "configs/engine/v0.1.yaml")
    minima = config.quotas.minima(config.target_verified)
    assert (minima["three_calls"], minima["no_call"], minima["error_recovery"]) == (1800, 1380, 960)
    assert (config.audit_every, config.audit_sample) == (500, 20)
    with pytest.raises(ConfigError, match="is provisional"):
        evaluation_for(config, ROOT)
    open_now = config.model_copy(update={"require_frozen_evaluation": False})
    assert evaluation_for(open_now, ROOT).frozen is False


@pytest.mark.parametrize("name", ["v0.1", "pilot"])
def test_each_teacher_job_serves_what_the_campaign_expects(name):
    config = load_campaign(ROOT / f"configs/engine/{name}.yaml")
    for teacher in config.teachers().values():
        command = yaml.safe_load((ROOT / teacher.serve_job).read_text("utf-8"))["command"]
        options = dict(zip(command[3::2], command[4::2], strict=False))
        assert command[:3] == ["vllm", "serve", teacher.model]
        assert options["--revision"] == options["--tokenizer-revision"] == teacher.revision
        assert options["--served-model-name"] == teacher.served_name
        assert int(options["--max-model-len"]) == config.max_model_len
        assert int(options["--max-num-seqs"]) == config.max_in_flight
        assert command[-2:] == ["--quantization", teacher.precision]


def test_the_pilot_covers_every_domain_and_policy():
    config = load_campaign(ROOT / "configs/engine/pilot.yaml")
    found = set()
    for task_id in config.tasks:
        domain, template, seed = task_id.split("/")
        found.add((domain, load_domain(domain).task(template, int(seed), "train").call_policy))
    policies = ("must_call", "no_call", "clarify")
    assert found == {(domain, policy) for domain in TRAINING_DOMAINS for policy in policies}
    assert len(config.tasks) * len(config.sample_temperatures) == 45


def test_speed_settings_do_not_change_the_campaign():
    index = evaluation()
    digest = campaign().digest(index)
    limits = {"max_attempts": 5, "max_output_tokens": 5, "stale_batches": 5}
    faster = campaign(max_in_flight=2, limits=limits, infrastructure_retries=3)
    assert faster.digest(index) == digest
    assert campaign(top_k=63).digest(index) != digest
    assert campaign().digest(evaluation("new instruction")) != digest


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"domains": ["ops", "pr_review"]}, "never pr_review"),
        ({"tasks": ["pr_review/approve/1"]}, "outside the campaign"),
        ({"split": "test"}, "train"),
        ({"teacher": served(model="Qwen/Qwen3-32B")}, "may not generate"),
        ({"teacher": served(revision="main")}, "full commit hash"),
        ({"teacher": served()}, "a person must audit"),
        ({"max_tokens_per_turn": 20000}, "does not fit"),
        ({"tasks": ["ops/flag_value/1100005"]}, "belongs to test"),
        ({"unknown": 1}, "Extra inputs"),
    ],
)
def test_bad_campaigns_are_refused(change, message):
    with pytest.raises(ValidationError, match=message):
        campaign(**change)


MOUNTS = "/dev/sdd / ext4 rw 0 0\nD:\\134 /mnt/d 9p rw 0 0\nnas:/x /srv/my\\040share nfs4 rw 0 0"


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("/home/a/b", "ext4"),
        ("/mnt/d/Code", "9p"),
        ("/mnt/data", "ext4"),
        ("/srv/my share", "nfs4"),
    ],
)
def test_the_mount_of_a_path_is_found(path, kind):
    assert filesystem_of(Path(path), MOUNTS) == kind


def test_the_store_must_be_on_a_local_disk(tmp_path, monkeypatch):
    config = campaign()
    environment = {"TEMPER_ENGINE_STORE": str(tmp_path / "store")}
    assert store_directory(config, None, environment) == tmp_path / "store" / "test"
    monkeypatch.setattr("temper_engine.config.filesystem_of", lambda path, mounts: "9p")
    with pytest.raises(ConfigError, match="is on a 9p mount"):
        store_directory(config, tmp_path)


def test_the_endpoint_must_serve_a_configured_teacher():
    config = campaign(teacher=served(), reviewer="human")
    environment = {"TEMPER_LLM_BASE_URL": "http://h/v1", "TEMPER_LLM_MODEL": "something-else"}

    async def go():
        async with teacher_sampler(config, environment):
            pass

    with pytest.raises(ConfigError, match="something-else is not a teacher"):
        asyncio.run(go())


# Review sheets


def test_a_sheet_shows_the_evidence_and_keeps_a_started_form(tmp_path):
    config, sampler = six_attempts()
    config = config.model_copy(update={"audit_every": 1, "reviewer": "human"})

    async def go():
        async with opened(config, tmp_path, sampler=sampler) as run:
            outcome = await run.run()
            ledger = run.engine.ledger
            audit = ledger.audit(outcome.detail["audit_id"])
            page, form = write_sheet(ledger, audit, tmp_path)
            text = page.read_text("utf-8")
            assert audit.sample[0] in text
            assert "ops.rollback_deploy" in text and "current_version" in text
            values = json.loads(form.read_text("utf-8"))
            assert values["rows"][0]["decision"] is None
            form.write_text("started", "utf-8")
            write_sheet(ledger, audit, tmp_path)
            assert form.read_text("utf-8") == "started"

    asyncio.run(go())
