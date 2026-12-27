"""Every committed job file becomes a request, for every provider that can price it."""

import pytest
from support import NOW, ROOT, config
from temper_cloud.config import ImageManifest, ImageRecord
from temper_cloud.environment import served_model
from temper_cloud.launch import rate_for
from temper_cloud.prices import UnknownRateError
from temper_cloud.providers.runpod import RunPodProvider
from temper_cloud.resolve import BudgetView, plan_submission, resolve_job

JOBS = sorted((ROOT / "configs/jobs").rglob("*.yaml"))
IMAGE = ImageRecord(
    repository="r", git_sha="c" * 40, digest="sha256:" + "d" * 64, lock_sha256="e" * 64
)


def resolved(path, provider):
    settings = config()
    images = ImageManifest(train=IMAGE, serve=IMAGE)
    return resolve_job(
        path, provider, "run", attempt_id="a", config=settings, images=images, root=ROOT
    )


@pytest.mark.parametrize("path", JOBS, ids=lambda path: path.stem)
def test_every_job_file_can_be_planned(path):
    job = resolved(path, "modal")
    budget = BudgetView(job_ceiling=10**8, monthly_remaining=10**8)
    plan = plan_submission(job, rate_for(job, "modal", config()), budget, now=NOW)
    assert plan.limited_by == "max_hours", "the cost limit must cover the hours at Modal's prices"
    if job.kind == "serve":
        assert served_model(job.command)


def test_each_export_is_served_under_its_own_name():
    folder = ROOT / "configs/jobs/exports"
    assert len(list(folder.iterdir())) == 14
    for path in folder.iterdir():
        assert served_model(resolved(path, "runpod").command) == path.stem


def test_a_job_can_ask_for_more_disk():
    job = resolved(ROOT / "configs/jobs/quantize_gemma4_31b.yaml", "runpod")
    budget = BudgetView(job_ceiling=10**8, monthly_remaining=10**8)
    plan = plan_submission(job, rate_for(job, "runpod", config()), budget, now=NOW)
    assert RunPodProvider(config().runpod).render(plan)["body"]["disk"] == 200


def test_the_cpu_merge_is_refused_where_it_has_no_price():
    job = resolved(ROOT / "configs/jobs/merge_gemma4_31b.yaml", "runpod")
    assert job.gpu is None and job.cpu.ram_gb == 96
    with pytest.raises(UnknownRateError, match="no RunPod CPU price"):
        rate_for(job, "runpod", config())


@pytest.mark.parametrize("path", JOBS, ids=lambda path: path.stem)
def test_vllm_leaves_gemma_messages_as_text(path):
    """Otherwise its template adds a space after the system prompt, which training never had."""
    command = resolved(path, "modal").command
    if "vllm" in command and any("gemma" in argument for argument in command):
        assert command[command.index("--chat-template-content-format") + 1] == "string"
