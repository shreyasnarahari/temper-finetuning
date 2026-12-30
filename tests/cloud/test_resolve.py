import json
import os
import subprocess
import sys
from datetime import timedelta

import pytest
from pydantic import ValidationError
from support import BATCH, DOLLAR, IMAGES, NOW, SERVE, config, make_plan, resolve
from temper_cloud.environment import container_environment, job_document
from temper_cloud.prices import Rate
from temper_cloud.resolve import (
    BudgetView,
    LaunchRefusedError,
    ResumeMismatchError,
    job_ceiling,
    plan_submission,
    require_same_training,
)
from temper_cloud.spec import served_model

TWO_DOLLARS = Rate("runpod", "fixture", gpu=2 * DOLLAR)
TRAIN_YAML = "lr: 0.0001\ntokenizer: tok@1\ndata:\n  ids_sha256: aa\nbatch:\n  effective: 16\n"


def with_config(tmp_path, text=TRAIN_YAML):
    (tmp_path / "train.yaml").write_text(text, "utf-8")
    return {**BATCH, "command": ["temper-train", "sft", "--config", "train.yaml", "--resume"]}


def balance(job=25, month=150, spent=0):
    return BudgetView(int(job * DOLLAR), int(month * DOLLAR), int(spent * DOLLAR))


def test_defaults_are_materialized_before_hashing(tmp_path):
    short = {k: v for k, v in BATCH.items() if k not in ("gpu", "max_cost_usd")}
    explicit = {**short, "gpu": "48gb-ada", "max_cost_usd": 15}
    first, second = resolve(tmp_path, short), resolve(tmp_path, explicit)
    assert first == second
    assert first.max_cost_usd == 15


def test_yaml_order_changes_nothing(tmp_path):
    reordered = dict(reversed(BATCH.items()))
    first, second = make_plan(tmp_path, BATCH), make_plan(tmp_path, reordered)
    assert first.job.training_identity == second.job.training_identity
    assert job_document(first) == job_document(second)


def test_provider_and_volume_do_not_change_the_training_identity(tmp_path):
    runpod = resolve(tmp_path, BATCH, "runpod")
    modal = resolve(tmp_path, BATCH, "modal", config=config(modal={"volume": "another"}))
    assert runpod.training_identity == modal.training_identity
    assert runpod.provider != modal.provider


def test_launcher_controls_do_not_change_the_training_identity(tmp_path):
    plain = resolve(tmp_path, {**BATCH, "command": ["temper-train", "smoke"]})
    command = ["temper-train", "smoke", "--resume", "--stop-after-checkpoint", "30"]
    controlled = resolve(tmp_path, {**BATCH, "command": command}, stop_after_checkpoint=30)
    assert plain.training_identity == controlled.training_identity


@pytest.mark.parametrize(
    ("old", "new", "field"),
    [
        ("lr: 0.0001", "lr: 0.0002", "config.lr"),
        ("tok@1", "tok@2", "config.tokenizer"),
        ("ids_sha256: aa", "ids_sha256: bb", "config.data.ids_sha256"),
        ("effective: 16", "effective: 32", "config.batch.effective"),
    ],
)
def test_changed_training_config_is_reported_by_field(tmp_path, old, new, field):
    before = resolve(tmp_path, with_config(tmp_path))
    after = resolve(tmp_path, with_config(tmp_path, TRAIN_YAML.replace(old, new)))
    assert before.training_identity != after.training_identity
    with pytest.raises(ResumeMismatchError) as caught:
        require_same_training(before.training_fields, after.training_fields)
    assert list(caught.value.changed) == [field]


def test_missing_training_config_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"train\.yaml"):
        resolve(tmp_path, {**BATCH, "command": ["temper-train", "--config", "train.yaml"]})


def test_invalid_job_never_echoes_the_secret(tmp_path):
    secret = "hf_" + "Z" * 32
    with pytest.raises(ValidationError) as caught:
        resolve(tmp_path, {**BATCH, "env": {"TOKEN": secret}})
    assert secret not in str(caught.value)


@pytest.mark.parametrize(
    ("job", "provider"),
    [(j, p) for j in (BATCH, SERVE) for p in ("local", "runpod", "modal")],
    ids=lambda value: value if isinstance(value, str) else value["kind"],
)
def test_resolution_reads_no_credentials(tmp_path, monkeypatch, job, provider):
    monkeypatch.setenv("HF_TOKEN", "sentinel-value-1")
    monkeypatch.setenv("RUNPOD_API_KEY", "sentinel-value-2")
    plan = make_plan(tmp_path, job, provider)
    rendered = json.dumps(container_environment(plan))
    assert "sentinel" not in rendered
    assert "HF_TOKEN" in plan.job.secrets
    assert ("VLLM_API_KEY" in plan.job.secrets) == (job["kind"] == "serve")


def test_an_argument_with_spaces_stays_one_argument(tmp_path):
    code = "import json, sys; print(json.dumps(sys.argv[1:]))"
    spaced = "a value with  spaces and 'quotes'"
    plan = make_plan(tmp_path, {**BATCH, "command": [sys.executable, "-c", code, spaced]})
    command = json.loads(container_environment(plan)["TEMPER_JOB_SPEC"])["command"]
    result = subprocess.run(command, capture_output=True, text=True, env={"PATH": os.defpath})
    assert json.loads(result.stdout) == [spaced]


def test_the_last_safe_deadline_is_85_minutes(tmp_path):
    """$3 at $2/hour buys 90 minutes. Two hours were requested. Five minutes are reserved."""
    job = resolve(tmp_path, {**BATCH, "max_hours": 2, "max_cost_usd": 3})
    ceiling = job_ceiling(job, config())
    view = BudgetView(ceiling, 150 * DOLLAR)
    plan = plan_submission(job, TWO_DOLLARS, view, now=NOW, reserve_seconds=300)
    assert plan.work_seconds == 85 * 60
    assert plan.limited_by == "job_balance"
    assert plan.reserved == 3 * DOLLAR
    assert plan.stop_at == NOW + timedelta(minutes=90)


def test_every_segment_stays_under_six_hours(tmp_path):
    job = resolve(tmp_path, {**BATCH, "max_hours": 20, "max_cost_usd": 100})
    plan = plan_submission(job, Rate("runpod", "x", gpu=1), balance(), now=NOW)
    assert plan.limited_by == "segment_limit"
    assert plan.work_seconds < plan.limit_seconds == 6 * 3600


def test_the_lower_cost_ceiling_applies(tmp_path):
    assert job_ceiling(resolve(tmp_path, {**BATCH, "max_cost_usd": 40}), config()) == 25 * DOLLAR
    assert job_ceiling(resolve(tmp_path, {**BATCH, "max_cost_usd": 4}), config()) == 4 * DOLLAR
    assert job_ceiling(resolve(tmp_path, {**BATCH, "max_cost_usd": None}), config()) == 25 * DOLLAR


@pytest.mark.parametrize(
    ("rate", "view", "message"),
    [
        (None, balance(), "no price is known"),
        (Rate("runpod", "free"), balance(), "price for runpod is zero"),
        (TWO_DOLLARS, balance(month=0), "monthly_balance is exhausted"),
        (TWO_DOLLARS, balance(job=3, spent=3), "job_balance is exhausted"),
        (TWO_DOLLARS, balance(month=0.1), "monthly_balance allows 180s"),
    ],
)
def test_refusals_name_the_limiting_value(tmp_path, rate, view, message):
    with pytest.raises(LaunchRefusedError, match=message):
        plan_submission(resolve(tmp_path, BATCH), rate, view, now=NOW)


def test_earlier_attempts_reduce_the_job_balance(tmp_path):
    """A retry inherits what the run already spent."""
    job = resolve(tmp_path, {**BATCH, "max_hours": 6})
    fresh = plan_submission(job, TWO_DOLLARS, balance(job=5), now=NOW)
    retry = plan_submission(job, TWO_DOLLARS, balance(job=5, spent=4), now=NOW)
    assert (fresh.limit_seconds, retry.limit_seconds) == (9000, 1800)


def test_unqualified_images_are_visible(tmp_path):
    record = IMAGES.train.model_copy(update={"digest": None})
    images = IMAGES.model_copy(update={"train": record})
    job = resolve(tmp_path, BATCH, images=images)
    assert not job.image_qualified
    assert job.image_ref.endswith(":unqualified")


@pytest.mark.parametrize(
    ("command", "model"),
    [
        (["vllm", "serve", "org/a", "--port", "1"], "org/a"),
        (["vllm", "serve", "org/a", "--served-model-name", "b"], "b"),
        (["python", "-m", "server", "--model=org/c"], "org/c"),
    ],
)
def test_served_model_is_read_from_the_command(command, model):
    assert served_model(command) == model


def test_served_model_must_be_named():
    with pytest.raises(ValueError, match="names no model"):
        served_model(["vllm", "serve", "--port", "1"])
