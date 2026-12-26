import pytest
from pydantic import ValidationError
from support import BATCH, SERVE
from temper_cloud.spec import JobSpec

SECRET = "hf_" + "A1b2C3d4" * 4


def spec(base=BATCH, **changes):
    return JobSpec.model_validate({**base, **changes})


def test_defaults_match_the_design():
    job = JobSpec(name="x", kind="batch", image="train", command=["true"])
    assert (job.gpu, job.max_hours, job.max_cost_usd) == ("48gb-ada", 6.0, 15)
    assert (job.secrets, job.cache_dir) == (["HF_TOKEN", "WANDB_API_KEY"], "/cache")
    assert (job.port, job.idle_minutes) == (None, 15)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"unknown": 1}, "Extra inputs"),
        ({"command": []}, "at least 1 item"),
        ({"command": [""]}, "at least 1 character"),
        ({"command": "temper-train smoke"}, "valid list"),
        ({"max_hours": 0}, "greater than 0"),
        ({"max_hours": -1}, "greater than 0"),
        ({"max_cost_usd": 0}, "greater than 0"),
        ({"port": 8000}, "cannot expose a port"),
        ({"gpu": "48gb-any", "command": ["vllm", "--quantization", "fp8"]}, "FP8 needs"),
        ({"gpu": "48gb-any", "requires_fp8": True}, "FP8 needs"),
        ({"gpu": None}, "set gpu, or give an explicit cpu"),
        ({"gpu": "48gb-ada", "cpu": {"vcpus": 8, "ram_gb": 96}}, "zero GPUs"),
        ({"secrets": ["HF_TOKEN", "HF_TOKEN"]}, "twice"),
        ({"env": {"HF_HOME": "/elsewhere"}}, "set by the launcher"),
        ({"env": {"RUNPOD_POD_ID": "x"}}, "belongs to one provider"),
    ],
)
def test_rejects(changes, message):
    with pytest.raises(ValidationError, match=message):
        spec(**changes)


def test_serve_needs_a_port():
    with pytest.raises(ValidationError, match="needs a port"):
        spec(SERVE, port=None)


@pytest.mark.parametrize(
    "changes",
    [
        {"env": {"HF_TOKEN": SECRET}},
        {"env": {"HARMLESS": SECRET}},
        {"env": {"DB_PASSWORD": "hunter2hunter2"}},
        {"secrets": [SECRET]},
        {"command": ["run", "--token", SECRET]},
        {"extra": SECRET},
    ],
)
def test_secret_values_are_rejected_and_never_echoed(changes):
    with pytest.raises(ValidationError) as caught:
        spec(**changes)
    assert SECRET not in str(caught.value)
    assert "hunter2" not in str(caught.value)


def test_cpu_allocation_has_no_gpu():
    values = {key: value for key, value in BATCH.items() if key != "gpu"}
    job = JobSpec.model_validate({**values, "cpu": {"vcpus": 16, "ram_gb": 128}})
    assert job.gpu is None
    assert job.cpu.ram_gb == 128
