"""The shipped runs against the numbers in Plan 04, and what the commands refuse."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from support import ROOT
from temper_cloud.spec import JobSpec
from temper_train.cli import app
from temper_train.config import SftConfig, load_grpo, load_sft
from typer.testing import CliRunner

RUNS = {
    # rows, epochs, updates, rank, alpha, context, milestones, dev updates
    "gemma4_31b": (6000, 1, 375, 32, 64, 6144, [188, 375], [188, 375]),
    "ministral3_14b": (8000, 1, 500, 32, 64, 8192, [250, 500], [250, 500]),
    "gemma4_e4b": (8000, 2, 1000, 16, 32, 8192, [125, 250, 500, 1000], [500, 1000]),
    "gemma4_e4b_nocall": (4000, 1, 250, 16, 32, 8192, [125, 250], [125, 250]),
    "gemma4_e4b_r64": (4000, 1, 250, 64, 128, 8192, [125, 250], [125, 250]),
}


def load(name):
    return load_sft(ROOT / "configs" / "train" / f"sft_{name}.yaml")


@pytest.mark.parametrize("name", sorted(RUNS))
def test_the_shipped_runs_match_the_plan(name):
    rows, epochs, updates, rank, alpha, context, milestones, dev = RUNS[name]
    config = load(name)
    assert (config.data.rows, config.epochs, config.updates) == (rows, epochs, updates)
    assert (config.adapter.rank, config.adapter.alpha) == (rank, alpha)
    assert config.context == context
    assert config.effective_batch == 16
    assert config.warmup_updates == -(-3 * updates // 100)
    assert sorted(config.milestones) == milestones
    assert [config.update_at(count) for count in config.dev_rows] == dev


@pytest.mark.parametrize("name", sorted(RUNS))
def test_every_run_has_a_job_that_starts_it(name):
    job = JobSpec.model_validate(
        yaml.safe_load((ROOT / "configs/jobs" / f"sft_{name}.yaml").read_text("utf-8"))
    )
    assert job.name == load(name).run
    assert job.command[:4] == ["temper-train", "sft", "--config", f"configs/train/sft_{name}.yaml"]
    assert "--resume" in job.command and job.image == "train"
    assert job.max_hours < 6


def test_the_training_bases_are_the_evaluated_bases():
    bases = yaml.safe_load((ROOT / "configs/eval/bases.yaml").read_text("utf-8"))["runs"]
    evaluated = {(row["model"], row["revision"]) for row in bases}
    families = yaml.safe_load((ROOT / "configs/train/families.yaml").read_text("utf-8"))
    for name in RUNS:
        config = load(name)
        assert config.data.mixture.name == "sft-v1"
        assert (config.base.repository, config.base.revision) in evaluated
        family = families[config.family]
        assert (family["repository"], family["revision"]) in evaluated


def test_the_ablations_change_one_thing_each():
    main, nocall, rank = (load(f"gemma4_e4b{suffix}") for suffix in ("", "_nocall", "_r64"))
    assert main.adapter == nocall.adapter
    assert rank.adapter.alpha / rank.adapter.rank == main.adapter.alpha / main.adapter.rank
    for other in (nocall, rank):
        assert (other.base, other.optimizer, other.seed) == (main.base, main.optimizer, main.seed)
    assert (nocall.data.subset, rank.data.subset) == ("no-call-ablation", "prefix")


def test_saving_and_scoring_do_not_belong_to_the_identity():
    config = load("gemma4_e4b")
    tokenizer = {"template": "t", "vocabulary": "v"}
    identity = config.identity("o", tokenizer)
    for change in ({"save_every": 50}, {"milestone_rows": (16,)}, {"purpose": "x"}):
        assert config.model_copy(update=change).identity("o", tokenizer) == identity
    for change in ({"seed": 1}, {"context": 4096}, {"warmup_share": 0.1}, {"epochs": 1}):
        assert config.model_copy(update=change).identity("o", tokenizer) != identity
    assert config.identity("other order", tokenizer) != identity
    assert config.identity("o", {**tokenizer, "template": "other"}) != identity


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"packing": True}, "False"),
        ({"milestone_rows": [20_000]}, "within 16000 rows"),
        (
            {"base": {"repository": "Qwen/Qwen3", "revision": "a" * 40, "storage": "bf16"}},
            "may not",
        ),
        ({"base": {"repository": "x/y", "revision": "main", "storage": "bf16"}}, "revision"),
        ({"surprise": 1}, "Extra inputs"),
    ],
)
def test_bad_configurations_are_refused(change, message):
    raw = yaml.safe_load((ROOT / "configs/train/sft_gemma4_e4b.yaml").read_text("utf-8"))
    with pytest.raises(ValidationError, match=message):
        SftConfig.model_validate({**raw, **change})


def run(*arguments, monkeypatch, **environment):
    monkeypatch.chdir(ROOT)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    return CliRunner().invoke(app, list(arguments))


def test_a_mixture_needs_a_frozen_suite(monkeypatch):
    result = run("mix", "--config", "configs/train/sft-v1.yaml", monkeypatch=monkeypatch)
    assert result.exit_code == 2
    assert "error:" in result.output


def test_training_needs_a_pinned_order(monkeypatch, tmp_path):
    raw = yaml.safe_load((ROOT / "configs/train/sft_gemma4_e4b.yaml").read_text("utf-8"))
    path = tmp_path / "run.yaml"
    path.write_text(json.dumps({**raw, "loader": "transformers"}), "utf-8")
    result = run(
        "sft",
        "--config",
        str(path),
        monkeypatch=monkeypatch,
        TEMPER_RUN_ID="r",
        TEMPER_ATTEMPT_ID="a",
        TEMPER_OUTPUT_DIR=str(tmp_path / "out"),
    )
    assert result.exit_code == 2
    assert "order_sha256 is not pinned" in result.output


def test_only_finished_directories_are_published(monkeypatch, tmp_path):
    store = str(tmp_path / "store")
    result = run("publish", "docs", monkeypatch=monkeypatch, TEMPER_STORE_DIR=store)
    assert result.exit_code == 2 and "not a finished directory" in result.output


def test_a_published_directory_is_fetched_by_its_tag(monkeypatch, tmp_path):
    from temper_train.cli import _fetch

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TEMPER_STORE_DIR", str(tmp_path / "store"))
    source = tmp_path / "data" / "toy"
    (source / "nested").mkdir(parents=True)
    (source / "manifest.json").write_text("{}", "utf-8")
    (source / "nested" / "rows").write_text("1", "utf-8")
    result = CliRunner().invoke(app, ["publish", "data/toy"])
    assert result.exit_code == 0, result.output
    from pathlib import Path

    other = tmp_path / "container"
    other.mkdir()
    _fetch(other, Path("data/toy"))
    assert (other / "data/toy/nested/rows").read_text("utf-8") == "1"


def test_grpo_refuses_adapter_dropout(tmp_path):
    document = yaml.safe_load((ROOT / "configs/train/grpo_gemma4_e4b.yaml").read_text("utf-8"))
    document["adapter"] = {**document["adapter"], "dropout": 0.1}
    path = tmp_path / "grpo.yaml"
    path.write_text(yaml.safe_dump(document), "utf-8")
    with pytest.raises(ValidationError, match="dropout 0"):
        load_grpo(path)


def test_an_interrupted_download_is_completed_later(monkeypatch, tmp_path):
    """The manifest arrives before the shards. Alone it used to count as a finished download."""
    from temper_engine.remote import LocalStore
    from temper_train.cli import _fetch

    monkeypatch.setenv("TEMPER_STORE_DIR", str(tmp_path / "store"))
    store = LocalStore(tmp_path / "store", "frozen-toy")
    files = {"data/toy/manifest.json": b"{}", "data/toy/sft/a.parquet": b"rows"}
    store.pin("toy", store.commit(files, "freeze", None))
    download = LocalStore.download

    def cut(self, prefix, destination, revision=None):
        download(self, prefix, destination, revision)
        (destination / "data/toy/sft/a.parquet").unlink()
        raise ConnectionError("lost")

    monkeypatch.setattr(LocalStore, "download", cut)
    with pytest.raises(ConnectionError):
        _fetch(tmp_path, Path("data/toy"))
    assert not (tmp_path / "data/toy").exists()
    monkeypatch.setattr(LocalStore, "download", download)
    _fetch(tmp_path, Path("data/toy"))
    assert (tmp_path / "data/toy/sft/a.parquet").read_bytes() == b"rows"
    assert [path.name for path in (tmp_path / "data").iterdir()] == ["toy"]

    (tmp_path / "data/toy/manifest.json").unlink()
    with pytest.raises(ValueError, match="has no manifest"):
        _fetch(tmp_path, Path("data/toy"))
    assert (tmp_path / "data/toy/sft/a.parquet").exists()


def test_a_wrong_path_is_named_when_training_starts(monkeypatch, tmp_path):
    values = {"TEMPER_RUN_ID": "r", "TEMPER_ATTEMPT_ID": "a", "TEMPER_OUTPUT_DIR": str(tmp_path)}
    result = run(
        "sft", "--config", str(tmp_path / "absent.yaml"), monkeypatch=monkeypatch, **values
    )
    assert result.exit_code == 2
    assert "absent.yaml" in result.stderr


ORDER = """
import sys, types
class Finder:
    def find_spec(self, name, path=None, target=None):
        if name == "unsloth":
            print("transformers" in sys.modules or "trl" in sys.modules)
            raise SystemExit(0)
sys.meta_path.insert(0, Finder())
from typer.testing import CliRunner
from temper_train import cli
import temper_train.config as config
new = types.SimpleNamespace
pins = new(order_sha256="a", ids_sha256="a")
settings = new(loader="unsloth", parent=new(pinned=lambda: None), data=pins)
config.load_sft = config.load_dpo = config.load_grpo = lambda path: settings
sys.argv = ["temper-train", sys.argv[1], "--config", "x"]
cli.app()
"""


@pytest.mark.parametrize("stage", ["sft", "dpo", "grpo"])
def test_unsloth_is_imported_before_the_libraries_it_patches(stage, tmp_path):
    pytest.importorskip("transformers", reason="needs the parity group")
    values = {"TEMPER_RUN_ID": "r", "TEMPER_ATTEMPT_ID": "a", "TEMPER_OUTPUT_DIR": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-c", ORDER, stage],
        env={**os.environ, **values},
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "False", result.stderr
