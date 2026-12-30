"""Every committed job file becomes a request, for every provider that can price it."""

import pytest
from support import DOLLAR, NOW, ROOT, config
from temper_cloud.config import ImageManifest, ImageRecord
from temper_cloud.launch import rate_for
from temper_cloud.prices import UnknownRateError
from temper_cloud.providers.runpod import RunPodProvider
from temper_cloud.resolve import BudgetView, job_ceiling, plan_submission, resolve_job
from temper_cloud.spec import served_model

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


def planned(path, provider):
    job, settings = resolved(path, provider), config()
    budget = BudgetView(job_ceiling(job, settings), monthly_remaining=150 * DOLLAR)
    return plan_submission(job, rate_for(job, provider, settings), budget, now=NOW)


@pytest.mark.parametrize("path", JOBS, ids=lambda path: path.stem)
def test_every_job_file_can_be_planned(path):
    """The cost limits are written for RunPod, the default provider. Modal costs about twice as
    much, so there a limit may end a job early. The CPU merge has a price on Modal only."""
    provider = "modal" if resolved(path, "modal").gpu is None else "runpod"
    plan = planned(path, provider)
    assert plan.limited_by == "max_hours", f"max_cost_usd ends the job after {plan.limit_seconds}s"
    assert planned(path, "modal").work_seconds > 0
    if plan.job.kind == "serve":
        assert served_model(plan.job.command)


def test_the_grpo_run_can_pay_for_its_three_launches():
    """The limit covers the whole run, because a resumed launch subtracts what the run has spent."""
    job, settings = resolved(ROOT / "configs/jobs/grpo_e4b.yaml", "runpod"), config()
    rate, spent = rate_for(job, "runpod", settings), 0
    for _ in range(3):
        budget = BudgetView(job_ceiling(job, settings), 150 * DOLLAR, run_spend=spent)
        plan = plan_submission(job, rate, budget, now=NOW)
        assert (plan.limited_by, plan.limit_seconds) == ("max_hours", 6 * 3600)
        spent += plan.reserved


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
