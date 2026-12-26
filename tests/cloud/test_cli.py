import json

import pytest
from support import BATCH, ROOT, write_job
from temper_cloud import cli
from typer.testing import CliRunner

SMOKE = "configs/jobs/smoke.yaml"


@pytest.fixture
def invoke(monkeypatch, tmp_path):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("TEMPER_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("COLUMNS", "200")
    return lambda *arguments: CliRunner().invoke(cli.app, list(arguments))


@pytest.mark.parametrize("provider", ["local", "runpod", "modal"])
def test_dry_run_prints_a_plan_and_records_nothing(invoke, provider, tmp_path):
    result = invoke("run", SMOKE, "--provider", provider, "--dry-run", "--run-id", "r1")
    assert result.exit_code == 0, result.output
    plan = json.loads(result.stdout)
    assert (plan["provider"], plan["run_id"]) == (provider, "r1")
    assert plan["work_seconds"] == plan["limit_seconds"] - 300
    assert not (tmp_path / "state").exists()


def test_training_identity_is_the_same_on_every_provider(invoke):
    plans = [
        json.loads(invoke("run", SMOKE, "--provider", name, "--dry-run").stdout)
        for name in ("local", "runpod", "modal")
    ]
    assert len({plan["training_identity"] for plan in plans}) == 1


@pytest.mark.parametrize("provider", ["runpod", "modal"])
def test_unqualified_images_cannot_launch(invoke, provider, monkeypatch, tmp_path):
    from support import IMAGES

    record = IMAGES.train.model_copy(update={"digest": None})
    images = IMAGES.model_copy(update={"train": record})
    monkeypatch.setattr(cli, "load_images", lambda config, root: images)
    result = invoke("run", SMOKE, "--provider", provider)
    assert result.exit_code == 2
    assert "no qualified digest" in result.stderr


def test_errors_never_print_a_secret(invoke, tmp_path):
    secret = "hf_" + "Q" * 32
    job = write_job(tmp_path, {**BATCH, "env": {"HF_TOKEN": secret}})
    result = invoke("run", str(job), "--provider", "local")
    assert result.exit_code == 2
    assert "looks like a secret" in result.stderr
    assert secret not in result.output


def test_a_serve_job_is_refused_by_run(invoke, tmp_path):
    from support import SERVE

    result = invoke("run", str(write_job(tmp_path, SERVE)), "--provider", "local")
    assert result.exit_code == 2
    assert "use temper-cloud serve" in result.stderr


def test_doctor_reports_missing_credentials(invoke):
    result = invoke("doctor", "--provider", "runpod")
    assert result.exit_code == 1
    assert "FAIL credentials: RUNPOD_API_KEY is not set" in result.stdout


def test_doctor_passes_locally(invoke):
    result = invoke("doctor", "--provider", "local")
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("command", [["logs"], ["stop"]])
def test_unknown_references_are_explained(invoke, command):
    result = invoke(*command, "absent")
    assert result.exit_code == 2
    assert "no attempt matches absent" in result.stderr


def test_cost_of_an_empty_ledger(invoke):
    result = invoke("cost")
    assert result.exit_code == 0
    assert "committed: $0.0000" in result.stdout
