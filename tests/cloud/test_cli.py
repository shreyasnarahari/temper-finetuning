import json
from datetime import UTC, datetime, timedelta

import pytest
from support import BATCH, ROOT, make_plan, write_job
from temper_cloud import cli
from temper_cloud.providers.base import ProviderError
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


def test_reconcile_reports_a_job_the_ledger_does_not_know(invoke, monkeypatch):
    from temper_cloud.providers.runpod import RunPodProvider

    monkeypatch.setattr(RunPodProvider, "live_attempts", lambda self: {"a-lost": "pod9"})
    stopped = []
    monkeypatch.setattr(RunPodProvider, "request_stop", lambda self, handle: stopped.append(handle))
    result = invoke("reconcile", "--provider", "runpod", "--stop-stale")
    assert result.exit_code == 1
    assert "a-lost: live on runpod as pod9, but not in the ledger" in result.stdout
    assert stopped == []


def test_reconcile_is_quiet_when_nothing_is_live(invoke):
    result = invoke("reconcile")
    assert (result.exit_code, result.stdout) == (0, "")


def test_modal_reconcile_does_not_settle_a_handle_less_attempt_at_zero(
    invoke, monkeypatch, tmp_path
):
    from fake_providers import FakeGateway
    from support import config
    from temper_cloud.ledger import Ledger
    from temper_cloud.providers.modal import ModalProvider

    ledger = Ledger(tmp_path / "state" / "launches.sqlite")
    plan = make_plan(tmp_path, provider="modal")
    ledger.reserve(plan, 150_000_000)
    gateway = FakeGateway()
    provider = ModalProvider(config().modal, gateway=gateway)
    monkeypatch.setattr("temper_cloud.cli._provider", lambda *args: provider)
    result = invoke("reconcile")
    row = ledger.find(plan.job.attempt_id)
    assert result.exit_code == 1
    assert (row["state"], row["settled"]) == ("unknown", None)

    provider.create(plan)
    app = gateway.live["temper-a1"]
    app["tasks"] = "1"
    assert invoke("reconcile").exit_code == 1
    assert gateway.stopped == ["temper-a1"]
    assert ledger.find("a1")["settled"] is None
    app["tasks"] = "0"
    assert invoke("reconcile").exit_code == 0
    row = ledger.find("a1")
    assert (row["state"], row["settled"]) == ("stopped", plan.reserved)
    assert invoke("reconcile").exit_code == 0
    ledger.reserve(make_plan(tmp_path, provider="modal", attempt="a2"), 150_000_000)


@pytest.fixture
def runpod(monkeypatch, tmp_path):
    """The ledger that the commands use, and a RunPod provider on a fake API."""
    import httpx
    from fake_providers import KEY, FakeRunPod
    from support import config
    from temper_cloud.ledger import Ledger
    from temper_cloud.providers.runpod import RunPodProvider

    api = FakeRunPod()
    provider = RunPodProvider(
        config().runpod,
        api_key=KEY,
        transport=httpx.MockTransport(api),
        sleep=lambda seconds: None,
    )
    monkeypatch.setattr("temper_cloud.cli._provider", lambda *arguments: provider)
    return api, provider, Ledger(tmp_path / "state" / "launches.sqlite")


def submitting(ledger, tmp_path, age, attempt="a1", provider="runpod", **options):
    now = datetime.now(UTC) - timedelta(seconds=age)
    plan = make_plan(tmp_path, provider=provider, attempt=attempt, now=now, **options)
    ledger.reserve(plan, 150_000_000)
    return plan


def test_reconcile_leaves_a_launch_in_progress_alone(invoke, runpod, tmp_path):
    _, provider, ledger = runpod
    plan = submitting(ledger, tmp_path, age=30)
    result = invoke("reconcile")
    assert result.exit_code == 1
    assert "a1: still being submitted" in result.stdout
    row = ledger.find("a1")
    assert (row["state"], row["settled"]) == ("submitting", None)

    ledger.place("a1", provider.submit(plan))  # what the other terminal does next
    row = ledger.find("a1")
    assert (row["state"], row["settled"]) == ("queued", None)


def test_reconcile_does_not_stop_a_modal_deployment_half_way(invoke, monkeypatch, tmp_path):
    from fake_providers import FakeGateway
    from support import config
    from temper_cloud.ledger import Ledger
    from temper_cloud.providers.modal import ModalProvider

    gateway = FakeGateway()
    provider = ModalProvider(config().modal, gateway=gateway)
    monkeypatch.setattr("temper_cloud.cli._provider", lambda *arguments: provider)
    ledger = Ledger(tmp_path / "state" / "launches.sqlite")
    provider.create(submitting(ledger, tmp_path, age=1100, provider="modal"))
    assert invoke("reconcile").exit_code == 1
    assert gateway.stopped == []
    assert ledger.find("a1")["state"] == "submitting"


def test_a_lost_launch_is_released_once_it_cannot_appear_any_more(invoke, runpod, tmp_path):
    _, provider, ledger = runpod
    submitting(ledger, tmp_path, age=30)
    ledger.update("a1", state="unknown")
    result = invoke("reconcile")
    assert "a1: not listed yet" in result.stdout
    assert ledger.find("a1")["settled"] is None
    submitting(ledger, tmp_path, age=provider.submit_seconds + 60, attempt="a2", run_id="run-2")
    assert invoke("reconcile").exit_code == 1
    row = ledger.find("a2")
    assert (row["state"], row["settled"]) == ("failed", 0)


def test_a_handle_withdraws_an_earlier_settlement(runpod, tmp_path):
    _, _, ledger = runpod
    plan = submitting(ledger, tmp_path, age=0)
    ledger.update("a1", state="failed", settled=0)
    ledger.place("a1", "pod1")
    assert ledger.run_spend("run-1") == plan.reserved


@pytest.mark.parametrize("command", [["reconcile", "--stop-stale"], ["cost", "--update"]])
def test_one_attempt_that_cannot_be_checked_does_not_hide_the_others(
    invoke, runpod, tmp_path, command
):
    api, provider, ledger = runpod
    for index in (1, 2):
        plan = submitting(ledger, tmp_path, 30 - index, f"a{index}", run_id=f"run-{index}")
        ledger.place(f"a{index}", provider.submit(plan))
    describe = provider.describe

    def broken(handle):
        if handle == "pod1":
            raise ProviderError("GET /v2/pods/pod1 kept failing: HTTP 503")
        return describe(handle)

    provider.describe = broken
    provider.billed = lambda handle: None
    api.pods["pod2"].update({"status": "EXITED", "restarts": {"lastExitCode": 0}})
    result = invoke(*command)
    assert result.exit_code == 1
    assert "kept failing: HTTP 503" in result.output
    assert ledger.find("a1")["state"] == "queued"
    assert ledger.find("a2")["state"] == "done"


def test_a_serve_job_without_a_model_never_reserves_money(invoke, tmp_path):
    from support import SERVE
    from temper_cloud.ledger import Ledger

    job = {**SERVE, "command": ["python", "-m", "http.server"]}
    result = invoke("serve", str(write_job(tmp_path, job)), "--provider", "local")
    assert result.exit_code == 2
    assert "names no model" in result.stderr
    assert Ledger(tmp_path / "state" / "launches.sqlite").attempts() == []


@pytest.mark.parametrize(("provider", "short"), [("runpod", False), ("modal", True)])
def test_a_job_that_its_cost_limit_cuts_short_says_so(invoke, provider, short):
    job = "configs/jobs/sft_gemma4_e4b.yaml"
    result = invoke("run", job, "--provider", provider, "--dry-run")
    assert result.exit_code == 0, result.output
    assert ("ends this job after 2.05 hours" in result.stderr) is short
