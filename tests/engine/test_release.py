"""Freeze a small campaign, download it somewhere else and try to break the copy."""

import asyncio
import json
import shutil

import pytest

pytest.importorskip("langgraph", reason="needs the engine group")

from enginekit import ROOT, campaign, evaluation, opened
from temper_engine.campaign import approve_all, checked_decision
from temper_engine.dataset import FileEntry, file_sha256, read_manifest, read_shard, write_manifest
from temper_engine.importers.pools import (
    CURVE,
    build_imports,
    import_problems,
    load_imports,
)
from temper_engine.release import (
    ReleaseError,
    build_release,
    eligibility,
    enough_correct,
    is_sealed,
    publication_audit,
    seal,
    stage,
    validate_release,
)
from temper_engine.remote import LocalStore, StoreError
from temper_engine.store import LedgerError
from temper_sandbox.core.identity import sandbox_hash
from temper_sandbox.core.storage import read_parquet, write_parquet
from typer.testing import CliRunner

SUITES = "configs/eval/suites.yaml"


def run_campaign(directory, work, config=None):
    async def go():
        async with opened(config or campaign(), directory) as run:
            assert (await run.run()).status == "complete"
            return work(run.engine)

    return asyncio.run(go())


def reviewed(engine, wrong=0):
    """The publication audit, with some rows judged wrong."""
    audit = publication_audit(engine.ledger, 1)
    form = approve_all(audit)
    for row in form["rows"][:wrong]:
        row |= {"decision": "reject", "defects": ["ungrounded_answer"]}
        row["checks"] = {**row["checks"], "grounded_answer": "fail"}
    engine.ledger.finish_publication(audit, checked_decision(audit, form))
    return audit


@pytest.fixture(scope="module")
def sealed(tmp_path_factory):
    base = tmp_path_factory.mktemp("release")

    def work(engine):
        reviewed(engine)
        return build_release(engine, base / "v", commit="c" * 40)

    run_campaign(base / "store", work)
    return base / "v"


@pytest.fixture
def copy(sealed, tmp_path):
    return shutil.copytree(sealed, tmp_path / "copy")


def problems(root):
    return validate_release(root, evaluation(), processes=1)


def test_a_sealed_version_is_valid_and_describes_itself(sealed):
    assert validate_release(sealed, evaluation(), processes=2) == problems(sealed) == []
    manifest = read_manifest(sealed)
    assert manifest["status"] == "sealed"
    assert manifest["coverage"]["rows"] == 20
    assert manifest["audits"]["publication"]["current"]["correct"] == 20
    assert manifest["audits"]["blocks"] == 2
    assert sum(manifest["dispositions"].values()) > 20
    kinds = {entry["kind"]: entry["public"] for entry in manifest["files"]}
    assert kinds == {"traj": True, "failures": False}
    assert manifest["campaign"]["identity"]["config"]["sample_temperatures"] == [0.3, 0.7, 1.0]


def edit_rows(root, kind, edit):
    """Change the rows of a shard and make the checksums fit, so only the content gives it away."""
    from temper_engine.dataset import ids_sha256, row_id

    manifest = read_manifest(root)
    entry = next(e for e in manifest["files"] if e["kind"] == kind)
    rows = edit(read_shard(root, FileEntry.model_validate(entry)))
    write_parquet(root / entry["path"], rows)
    entry |= {
        "rows": len(rows),
        "ids_sha256": ids_sha256([row_id(row) for row in rows]),
        "sha256": file_sha256(root / entry["path"]),
    }
    write_manifest(root, manifest)


def changed_verdict(rows):
    values = json.loads(rows[0].model_dump_json())
    values["trajectory"]["verdict"]["steps"] += 1
    return [type(rows[0]).model_validate(values), *rows[1:]]


def test_a_missing_shard_is_reported(copy):
    path = next(e["path"] for e in read_manifest(copy)["files"] if e["kind"] == "traj")
    (copy / path).unlink()
    assert f"{path} is missing" in problems(copy)


def test_a_changed_byte_is_reported(copy):
    path = copy / read_manifest(copy)["files"][0]["path"]
    path.write_bytes(path.read_bytes()[:-1] + b"x")
    assert any("does not match its checksum" in line for line in problems(copy))


def test_a_changed_verdict_is_found_by_the_replay(copy):
    edit_rows(copy, "traj", changed_verdict)
    assert any("quarantined: replay_differs:verdict" in line for line in problems(copy))


def test_a_repeated_row_is_reported(copy):
    edit_rows(copy, "traj", lambda rows: [*rows[:-1], rows[0]])
    assert any("appears in" in line for line in problems(copy))


def test_missing_rows_break_the_quota_and_the_counts(copy):
    def without_no_call(rows):
        return [row for row in rows if row.task.call_policy != "no_call"]

    edit_rows(copy, "traj", without_no_call)
    found = problems(copy)
    assert any(line.startswith("the no_call quota is") for line in found)
    assert "the coverage counts in the manifest differ from the rows" in found
    assert "the training task list differs from the rows" in found


def test_a_success_among_the_failures_is_reported(copy):
    good = read_shard(copy, FileEntry.model_validate(read_manifest(copy)["files"][0]))
    edit_rows(copy, "failures", lambda rows: [*rows, good[0]])
    assert any("listed as a failure" in line for line in problems(copy))


def test_an_unlisted_file_is_reported(copy):
    (copy / "notes.txt").write_text("x")
    assert "notes.txt is not in the manifest" in problems(copy)


def test_evaluation_text_is_reported(sealed):
    rows = read_shard(sealed, FileEntry.model_validate(read_manifest(sealed)["files"][0]))
    text = max((row.task.instruction for row in rows), key=lambda text: len(text.split()))
    found = validate_release(sealed, evaluation(text), processes=1)
    assert any("overlaps an evaluation instruction" in line for line in found)


def test_sealing_without_an_audit_is_reported(copy):
    manifest = read_manifest(copy)
    manifest["audits"]["publication"].pop("current")
    write_manifest(copy, manifest)
    assert "the version is sealed without a sufficient publication audit" in problems(copy)


# The publication audit


def test_the_audit_threshold_is_ninety_percent():
    def share(correct, reviewed=200):
        return enough_correct({"current": {"correct": correct, "reviewed": reviewed}}, 6000)

    assert (share(180), share(179), share(150, 150)) == (True, False, False)
    assert not enough_correct({}, 6000)


def test_rejected_rows_are_replaced_and_the_first_result_is_kept(tmp_path):
    first = run_campaign(tmp_path / "store", lambda engine: reviewed(engine, wrong=3))

    def after(engine):
        ledger = engine.ledger
        assert ledger.publication_history()[0]["decision"]["rows"][0]["decision"] == "reject"
        kept = {row.traj_id for _, row in ledger.accepted()}
        assert len(kept) == 20 and not kept & set(first.sample[:3])
        second = publication_audit(ledger, 1)
        assert second.audit_id == "publication-2"
        candidate = build_release(engine, tmp_path / "a", commit="c")
        assert candidate["status"] == "candidate"
        with pytest.raises(ReleaseError, match="finish the quotas and the publication audit"):
            seal(tmp_path / "a", LocalStore(tmp_path / "hub", "staging"), evaluation(), 1)
        decision = checked_decision(second, approve_all(second))
        assert ledger.finish_publication(second, decision) is True
        assert ledger.finish_publication(second, decision) is False
        with pytest.raises(LedgerError, match="different result"):
            ledger.finish_publication(second, {**decision, "reviewer": "other"})
        final = build_release(engine, tmp_path / "b", commit="c")
        assert final["status"] == "sealed"
        assert [r["correct"] for r in final["audits"]["publication"]["rounds"]] == [17, 20]
        with pytest.raises(ReleaseError, match="is not empty"):
            build_release(engine, tmp_path / "b", commit="c")
        (tmp_path / "a" / "notes.md").write_text("mine")
        with pytest.raises(ReleaseError, match=r"holds notes\.md, which no build wrote"):
            build_release(engine, tmp_path / "a", commit="c")
        (tmp_path / "a" / "notes.md").unlink()
        again = build_release(engine, tmp_path / "a", commit="c")
        assert again["status"] == "sealed", "a candidate is written again after the audit"
        assert problems(tmp_path / "a") == []

    run_campaign(tmp_path / "store", after)


# Publishing


def test_a_tag_names_one_validated_upload_forever(sealed, tmp_path):
    store = LocalStore(tmp_path / "hub", "staging")
    done = seal(sealed, store, evaluation(), 1)
    assert done["tag"] == "test"
    prefix = "data/test/"
    assert set(store.list_files(prefix, done["revision"])) == {
        prefix + path.relative_to(sealed).as_posix() for path in sealed.rglob("*") if path.is_file()
    }
    with pytest.raises(StoreError, match="already names"):
        seal(sealed, store, evaluation(), 1)  # a second upload is another revision


def test_a_bad_upload_is_refused_after_the_download(copy, tmp_path):
    edit_rows(copy, "traj", changed_verdict)
    with pytest.raises(ReleaseError, match="replay_differs:verdict"):
        stage(copy, LocalStore(tmp_path / "hub", "staging"), evaluation(), 1)


# Imported pools

FIXTURES = ROOT / "tests/importers/fixtures"


def small_pools(tmp_path):
    """A raw directory in the real layout, with a config that pins it."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from temper_engine.importers.toucan import COLUMNS

    raw = tmp_path / "raw"
    pools = {}
    for name in ("when2call_train_sft", "when2call_train_pref"):
        path = raw / "when2call" / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(FIXTURES / f"{name}.jsonl", path)
        pools[name] = {"cap": 5, "files": {f"when2call/{name}.jsonl": file_sha256(path)}}
    rows = [json.loads(line) for line in (FIXTURES / "toucan.jsonl").open(encoding="utf-8")]
    files = {}
    for config in ("Kimi-K2", "OSS"):
        path = raw / "toucan" / config / "train-0.parquet"
        path.parent.mkdir(parents=True)
        mine = [{key: row[key] for key in COLUMNS} for row in rows if row["config"] == config]
        pq.write_table(pa.Table.from_pylist(mine), path)
        files[f"toucan/{config}/train-0.parquet"] = file_sha256(path)
    config = {
        "version": "imports-test",
        "seed": 1,
        "evaluation": SUITES,
        "curve_rows": 1,
        **pools,
        "toucan": {"cap": 4, "files": files},
        "xlam": {"cap": 5, "excluded": "gated"},
    }
    (tmp_path / "imports.yaml").write_text(json.dumps(config), "utf-8")
    return raw, load_imports(tmp_path / "imports.yaml")


@pytest.fixture(scope="module")
def imports(tmp_path_factory):
    base = tmp_path_factory.mktemp("imports")
    raw, config = small_pools(base)
    build_imports(config, raw, base / "out", ROOT, processes=1)
    return base


def test_pools_are_built_from_pinned_files(imports):
    manifest = read_manifest(imports / "out")
    stages = {name: report["stages"] for name, report in manifest["pools"].items()}
    assert stages["toucan"] == {
        "structural": 1,
        "provenance": 1,
        "overlap": 0,
        "duplicate": 0,
        "surplus": 0,
        "selected": 2,
    }
    assert manifest["pools"]["xlam"]["excluded"] == "gated"
    assert import_problems(imports / "out", manifest, evaluation()) == []
    entry = next(e for e in manifest["files"] if e["path"].startswith("imports/toucan"))
    first, second = read_shard(imports / "out", FileEntry.model_validate(entry))
    assert {first.lineage.config, second.lineage.config} == {"Kimi-K2", "OSS"}
    assert "Sacré-Cœur" in (first.model_dump_json() + second.model_dump_json())


def test_an_excluded_sft_pool_fails_with_a_clear_error(tmp_path):
    raw, _ = small_pools(tmp_path)
    document = json.loads((tmp_path / "imports.yaml").read_text("utf-8"))
    document["when2call_train_sft"] = {"cap": 5, "excluded": "not this build"}
    (tmp_path / "imports.yaml").write_text(json.dumps(document), "utf-8")
    with pytest.raises(RuntimeError, match="no curve sample"):
        build_imports(
            load_imports(tmp_path / "imports.yaml"), raw, tmp_path / "out", ROOT, processes=1
        )


def test_another_file_under_a_pinned_name_is_refused(tmp_path):
    raw, config = small_pools(tmp_path)
    with (raw / "when2call/when2call_train_sft.jsonl").open("a") as handle:
        handle.write("\n")
    with pytest.raises(RuntimeError, match="is not the pinned file"):
        build_imports(config, raw, tmp_path / "out", ROOT, processes=1)


def test_a_prohibited_generator_cannot_survive_in_a_shard(imports, tmp_path):
    root = shutil.copytree(imports / "out", tmp_path / "copy")

    def edit(rows):
        lineage = rows[0].lineage.model_copy(update={"generators": ["Qwen/Qwen3-32B"]})
        return [rows[0].model_copy(update={"lineage": lineage}), *rows[1:]]

    edit_rows(root, "imports", edit)
    found = import_problems(root, read_manifest(root), evaluation())
    assert any("unknown or prohibited generator" in line for line in found)
    (root / CURVE).write_text("[]")
    assert f"{CURVE} is missing or changed" in import_problems(
        root, read_manifest(root), evaluation()
    )


def test_a_release_carries_the_imports_beside_its_own_rows(imports, tmp_path):
    def work(engine):
        return build_release(engine, tmp_path / "v", commit="c", imports=imports / "out")

    manifest = run_campaign(tmp_path / "store", work)
    assert problems(tmp_path / "v") == []
    scopes = {entry["kind"]: entry["verification_scope"] for entry in manifest["files"]}
    assert scopes["traj"] == "sandbox"
    assert scopes["imports"] == scopes["import_pairs"] == "structural"
    assert set(manifest["licenses"]) == {"unlicensed-internal", "CC-BY-4.0", "Apache-2.0"}


def test_shortfalls_are_stated_per_plan(imports):
    found = eligibility(20, read_manifest(imports / "out"))
    assert found["needs"]["m4_mix"]["xlam"] == {"needed": 800, "available": 0, "shortfall": 800}
    assert found["needs"]["m4_mix"]["temper"]["shortfall"] == 4780


def test_the_reports_hold_counts_and_no_rows(imports, tmp_path):
    options = ("--imports", imports / "out", "--version", tmp_path / "none", "--out", tmp_path)
    assert cli("eligibility", *options).exit_code == 0
    supply = json.loads((tmp_path / "eligibility.json").read_text())
    assert supply["needs"]["m4_mix"]["temper"] == {
        "needed": 4800,
        "available": 0,
        "shortfall": 4800,
    }
    text = (tmp_path / "imports.json").read_text()
    assert "stages" in text and "umbrella" not in text


def test_different_arguments_survive_parquet(tmp_path, sealed):
    """Empty lists, nulls, Unicode and unlike argument shapes in one column."""
    rows = read_shard(sealed, FileEntry.model_validate(read_manifest(sealed)["files"][0]))
    write_parquet(tmp_path / "again.parquet", rows)
    assert read_parquet(tmp_path / "again.parquet", type(rows[0])) == rows
    shapes = {
        tuple(sorted(c.arguments))
        for r in rows
        for m in r.trajectory.messages
        for c in m.tool_calls
    }
    assert len(shapes) > 3


# Command line


def cli(*arguments, **environment):
    from temper_engine.cli import app

    return CliRunner().invoke(app, [str(a) for a in arguments], env=environment)


@pytest.fixture
def config_file(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    path = tmp_path / "campaign.yaml"
    path.write_text(campaign().model_dump_json(), "utf-8")
    return path


def test_the_whole_command_line(tmp_path, config_file):
    options = ("--config", config_file, "--store", tmp_path / "store")
    remote = {"TEMPER_STORE_DIR": str(tmp_path / "remote")}
    paused = cli("run", *options, "--max-batches", 1, **remote)
    assert (paused.exit_code, json.loads(paused.stdout)["status"]) == (4, "paused")
    refused = cli("run", *options)
    assert (refused.exit_code, "pass --resume" in refused.stderr) == (2, True)

    moved = ("--config", config_file, "--store", tmp_path / "elsewhere")
    assert json.loads(cli("restore", *moved, **remote).stdout)["watermark"]["batches"] == 1
    assert "already holds" in cli("restore", *moved, **remote).stderr
    done = cli("run", *moved, "--resume")
    assert (done.exit_code, json.loads(done.stdout)["accepted"]) == (0, 20)
    assert cli("snapshot", *moved, **remote).exit_code == 0
    assert "TEMPER_DATA_REPO" in cli("snapshot", *moved).stderr

    state = json.loads(cli("status", *moved).stdout)
    assert state["deficits"] == {}
    assert state["requests"]["outcomes"] == {"ok": state["usage"]["requests"]}

    drawn = cli("audit-final", *moved)
    assert "publication-1.md" in drawn.stdout
    blank = tmp_path / "elsewhere/test/audits/publication-1.json"
    assert "rows.0.decision" in cli("audit-final", *moved, "--form", blank).stderr
    form = json.loads(blank.read_text())
    form["reviewer"] = "someone"
    for row in form["rows"]:
        row |= {"decision": "accept", "checks": dict.fromkeys(row["checks"], "pass")}
    blank.write_text(json.dumps(form))
    recorded = cli("audit-final", *moved, "--form", blank)
    assert json.loads(recorded.stdout)["current"]["correct"] == 20


def test_human_audits_through_the_command_line(tmp_path, config_file, monkeypatch):
    """A form is written, filled in, recorded once and then used by the next run."""
    from temper_engine.config import Campaign

    # A scripted teacher with a human reviewer is allowed, a real one always has a human.
    values = json.loads(config_file.read_text()) | {"reviewer": "human", "audit_every": 20}
    config_file.write_text(Campaign.model_validate(values).model_dump_json())
    options = ("--config", config_file, "--store", tmp_path / "store")
    waiting = cli("run", *options)
    assert waiting.exit_code == 3
    folder = tmp_path / "store/test/audits"
    form = json.loads((folder / "block-0001.json").read_text())
    assert "has no" not in waiting.stdout
    assert cli("decide", folder / "block-0001.json", *options).exit_code == 2
    form["reviewer"] = "someone"
    for row in form["rows"]:
        row |= {"decision": "accept", "checks": dict.fromkeys(row["checks"], "pass")}
    (folder / "block-0001.json").write_text(json.dumps(form))
    assert "recorded" in cli("decide", folder / "block-0001.json", *options).stdout
    assert "nothing changed" in cli("decide", folder / "block-0001.json", *options).stdout
    assert cli("run", *options, "--resume").exit_code == 0


def test_the_real_campaign_refuses_to_start_early(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    result = cli("run", "--config", "configs/engine/v0.1.yaml", "--store", tmp_path)
    assert (result.exit_code, "is provisional" in result.stderr) == (2, True)
    result = cli("run", "--config", "configs/engine/pilot.yaml", "--store", tmp_path)
    assert (result.exit_code, "TEMPER_LLM_BASE_URL is not set" in result.stderr) == (2, True)


def test_validate_reads_a_version_from_its_files(sealed, tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    good = cli("validate", "--version", sealed.name, "--root", sealed.parent)
    assert (good.exit_code, "is valid (sealed)" in good.stdout) == (0, True)
    copy = shutil.copytree(sealed, tmp_path / "bad")
    edit_rows(copy, "traj", changed_verdict)
    bad = cli("validate", "--version", "bad", "--root", tmp_path)
    assert (bad.exit_code, "replay_differs:verdict" in bad.stderr) == (1, True)
    assert cli("validate", "--version", "none", "--root", tmp_path).exit_code == 2


def test_sandbox_identity_is_part_of_every_version(sealed):
    assert read_manifest(sealed)["sandbox_hash"] == sandbox_hash()


def test_a_build_that_fails_leaves_no_version_behind(imports, tmp_path):
    """The command took any directory for a finished version, so the second run did nothing."""
    target = tmp_path / "v"

    def work(engine):
        with pytest.raises(FileNotFoundError):
            build_release(engine, target, commit="c", imports=tmp_path / "absent")
        assert not target.exists() and not is_sealed(target)
        build_release(engine, target, commit="c", imports=imports / "out")

    run_campaign(tmp_path / "store", work)
    assert problems(target) == []
    assert [path.name for path in tmp_path.iterdir() if path.name.startswith(".")] == []


def test_a_directory_that_is_not_ours_is_never_replaced(tmp_path):
    target = tmp_path / "notes"
    target.mkdir()
    (target / "thesis.txt").write_text("keep me")

    def work(engine):
        with pytest.raises(ReleaseError, match="holds no candidate"):
            build_release(engine, target, commit="c")

    run_campaign(tmp_path / "store", work)
    assert (target / "thesis.txt").read_text() == "keep me"
