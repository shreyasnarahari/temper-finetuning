"""Scoring, resuming, completeness and reports with scripted models."""

import asyncio
import json

import httpx
import pytest
from support import ROOT
from temper_cloud.spec import JobSpec, served_model
from temper_engine.llm import GREEDY, ChatEndpoint
from temper_eval import cli
from temper_eval.metrics import IncompleteResultsError
from temper_eval.report import difficulty, failures, markdown, scorecard
from temper_eval.results import ResultStore
from temper_eval.runner import (
    ModelRun,
    endpoint_policies,
    load_matrix,
    pilot,
    score,
    store_path,
)
from temper_eval.suites import PROTOCOL, load
from temper_sandbox.core.errors import PolicyTransportError
from temper_sandbox.core.records import Message
from temper_sandbox.core.scripted import ScriptedPolicy
from temper_sandbox.domains import load_domain
from typer.testing import CliRunner

SUITE = load(ROOT / "configs/eval/suites.yaml")
RUN = load_matrix(ROOT / "configs/eval/bases.yaml")[0]
TASKS = {t.instruction: t for name in ("dev", "test", "heldout") for t in SUITE.tasks(ROOT, name)}


class Oracle:
    """Finds the golden script for whatever task it is given."""

    def __init__(self, wrong=lambda task: False):
        self._script = None
        self._wrong = wrong

    async def act(self, messages, tools):
        if self._script is None:
            task = TASKS[messages[1].content]
            domain = load_domain(task.domain)
            turns = ["I do not know."]
            if not self._wrong(task):
                turns = domain.compiled(task.template, task.seed).golden
            self._script = ScriptedPolicy.of(domain, turns)
        return await self._script.act(messages, tools)


def store(tmp_path, run=RUN):
    return ResultStore(store_path(tmp_path, run, SUITE), run.identity(SUITE))


def play(results, factory, **options):
    return asyncio.run(score(RUN, SUITE, ROOT, results, factory, **options))


@pytest.fixture(scope="module")
def perfect(tmp_path_factory):
    results = store(tmp_path_factory.mktemp("perfect"))
    progress = play(results, lambda decoding, seed: Oracle(lambda t: t.template == "read_diff"))
    return results, progress


def test_a_base_needs_exactly_1600_attempts(perfect):
    results, progress = perfect
    assert (progress.expected, progress.completed, progress.missing) == (1600, 1600, ())
    rows = results.rows()
    counts = {}
    for row in rows:
        counts[row.suite, row.mode] = counts.get((row.suite, row.mode), 0) + 1
    assert counts == {
        ("test", "greedy"): 300,
        ("heldout", "greedy"): 100,
        ("test", "sampled"): 900,
        ("heldout", "sampled"): 300,
    }
    assert len({row.traj_id for row in rows}) == 1600
    assert {row.seed for row in rows if row.mode == "sampled"} == {101, 202, 303}


def test_the_scorecard_is_exact(perfect):
    card = scorecard(RUN, SUITE, ROOT, perfect[0].rows())
    test, heldout = card["suites"]["test"], card["suites"]["heldout"]
    assert (test["n"], test["success_at_1"], test["pass_at_3"]) == (300, 1.0, 1.0)
    assert (heldout["n"], heldout["success_at_1"]) == (100, 0.95)
    assert test["no_call_accuracy"]["overall"] == {"value": 1.0, "count": 75, "total": 75}
    assert test["call_quality"]["exact_arguments"]["value"] == 1.0
    assert test["efficiency"]["successful"]["extra_steps"] == 0
    assert card["model_id"] == RUN.model_id
    table = markdown([card], SUITE)
    assert f"| {RUN.run_id} | heldout | 100 | 95.0 | 95.0 |" in table
    assert SUITE.suite_id in table and "provisional" in table


def test_failures_point_at_replayable_transcripts(perfect):
    results, _ = perfect
    ledger = failures(results.rows())
    assert len(ledger) == 5 * 4
    first = ledger[0]
    assert first["failed_checks"] == ["answer_lines", "called_tool"]
    envelope = results.envelope((first["task_id"], first["mode"], first["slot"]))
    assert envelope.trajectory.traj_id == first["traj_id"]


def test_a_resumed_run_repeats_nothing(tmp_path):
    results = store(tmp_path)
    played = []

    def factory(decoding, seed):
        played.append(seed)
        return Oracle()

    first = play(results, factory, suites=("dev",), limit=30)
    assert (first.expected, first.completed, len(first.missing)) == (100, 30, 70)
    second = play(results, factory, suites=("dev",))
    assert (second.completed, second.missing, len(played)) == (100, (), 100)


def test_a_dead_endpoint_leaves_gaps_and_blocks_the_report(tmp_path):
    results = store(tmp_path)
    calls = []

    class Flaky(Oracle):
        async def act(self, messages, tools):
            calls.append(1)
            raise PolicyTransportError("down")

    progress = play(results, lambda decoding, seed: Flaky(), suites=("dev",), limit=2)
    assert (progress.completed, len(calls)) == (0, 6), "three tries each, nothing scored"
    with pytest.raises(IncompleteResultsError, match="1600 attempts missing"):
        scorecard(RUN, SUITE, ROOT, results.rows())


def test_rows_from_another_version_block_the_report(perfect):
    rows = perfect[0].rows()
    rows[0] = rows[0].model_copy(update={"sandbox_hash": "old"})
    with pytest.raises(IncompleteResultsError, match="other versions"):
        scorecard(RUN, SUITE, ROOT, rows)


def test_a_result_file_belongs_to_one_run(tmp_path):
    path = store_path(tmp_path, RUN, SUITE)
    ResultStore(path, RUN.identity(SUITE))
    other = RUN.model_copy(update={"revision": "0" * 40})
    with pytest.raises(ValueError, match="belongs to another run"):
        ResultStore(path, other.identity(SUITE))


def test_an_unhelpful_model_scores_zero_through_the_real_client(tmp_path):
    reply = {"choices": [{"message": {"content": "Hello!"}, "finish_reason": "stop"}]}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=reply))

    async def run():
        async with ChatEndpoint("http://h/v1", RUN.run_id, transport=transport) as endpoint:
            policies = endpoint_policies(endpoint, RUN.family)
            return await score(RUN, SUITE, ROOT, store(tmp_path), policies, suites=("dev",))

    assert asyncio.run(run()).missing == ()
    rows = store(tmp_path).rows()
    assert len(rows) == 100 and not any(row.success for row in rows)


def test_the_protocol_and_the_client_agree():
    assert GREEDY.max_tokens == PROTOCOL["max_tokens_per_turn"]


def test_the_pilot_probe_covers_every_template_outside_the_suites(tmp_path):
    wanted = pilot()
    assert len(wanted) == 120
    assert {task.split for _, task in wanted.values()} == {"pilot"}
    assert not {task.task_id for _, task in wanted.values()} & {t.task_id for t in TASKS.values()}
    by_text = {task.instruction: task for _, task in wanted.values()}

    class Pilot(Oracle):
        async def act(self, messages, tools):
            task = by_text[messages[1].content]
            domain = load_domain(task.domain)
            if self._script is None:
                turns = domain.compiled(task.template, task.seed).golden
                turns = ["?"] if task.template == "rollback_one" else turns
                self._script = ScriptedPolicy.of(domain, turns)
            return await self._script.act(messages, tools)

    results = store(tmp_path)
    progress = play(results, lambda decoding, seed: Pilot(), wanted=wanted)
    assert progress.missing == ()
    report = difficulty(results.rows())
    assert (report["n"], report["passed"]) == (120, 119)
    assert report["by_domain"]["ops"] == {"passed": 19, "n": 20}
    assert report["by_kind"]["multi"] == {"passed": 29, "n": 30}
    assert report["failed_templates"] == ["ops/rollback_one"]


# The matrix and its serving jobs


@pytest.mark.parametrize(
    "run", load_matrix(ROOT / "configs/eval/bases.yaml"), ids=lambda r: r.run_id
)
def test_each_base_has_a_matching_serving_job(run):
    import yaml

    job = JobSpec.model_validate(yaml.safe_load((ROOT / run.serve_job).read_text("utf-8")))
    command = job.command
    assert served_model(command) == run.run_id
    assert command[2] == run.model
    assert command[command.index("--revision") + 1] == run.revision
    assert command[command.index("--tokenizer-revision") + 1] == run.tokenizer_revision
    assert job.uses_fp8 == (run.precision == "fp8")
    assert ("bfloat16" in command) == (run.precision == "bf16")


def test_model_ids_name_revision_adapter_and_precision():
    run = ModelRun.model_validate({**RUN.model_dump(), "adapter": "temper-ckpt@abc"})
    assert run.model_id == f"{RUN.model}@{RUN.revision}+temper-ckpt@abc#fp8"


def test_a_local_store_revision_can_enter_the_matrix():
    local = "79f5b79128654ea3bc6399afc24eea99"
    run = ModelRun.model_validate({**RUN.model_dump(), "revision": local})
    assert run.revision == local


# The command line


@pytest.fixture
def invoke(monkeypatch, tmp_path):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("TEMPER_EVAL_STORE", str(tmp_path / "store"))
    return lambda *arguments: CliRunner().invoke(cli.app, list(arguments))


def test_validate_suites_command(invoke):
    result = invoke("validate-suites")
    assert result.exit_code == 0, result.output
    assert (
        f"{SUITE.suite_id} is valid (provisional): dev 100, test 300, heldout 100" in result.output
    )


def test_report_refuses_without_results(invoke):
    result = invoke("report", "--stage", "base")
    assert result.exit_code == 1
    assert "has no results" in result.stderr


def test_scoring_refuses_a_changed_suite(invoke, tmp_path, monkeypatch):
    import shutil

    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    task = tmp_path / "configs" / "eval" / "tasks" / "dev.jsonl"
    task.write_text(task.read_text("utf-8") + "\n", "utf-8")
    monkeypatch.chdir(tmp_path)
    result = invoke("report", "--stage", "base")
    assert result.exit_code == 1
    assert "missing or changed" in result.output


def test_run_needs_an_endpoint_that_serves_the_named_model(invoke, monkeypatch):
    result = invoke("run", "--run-id", RUN.run_id)
    assert result.exit_code == 2
    assert "TEMPER_LLM_BASE_URL is not set" in result.stderr
    monkeypatch.setenv("TEMPER_LLM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("TEMPER_LLM_MODEL", "something-else")
    result = invoke("run", "--run-id", RUN.run_id, "--resume")
    assert result.exit_code == 2
    assert "serves something-else" in result.stderr


def test_the_index_can_be_read_line_by_line():
    text = (ROOT / "configs/eval/instruction_index.jsonl").read_text("utf-8")
    rows = [json.loads(line) for line in text.splitlines()]
    assert len(rows) == 5433
    assert all(row["text"].strip() for row in rows if row["source"] != "bfcl_irrelevance")


def test_messages_reach_the_oracle_unchanged():
    message = Message(role="user", content=next(iter(TASKS)))
    assert TASKS[message.content]


@pytest.mark.parametrize("kind", ["adapter", "vllm", "llamacpp"])
def test_scoring_checks_the_loaded_revision_even_on_resume(invoke, monkeypatch, tmp_path, kind):
    revision = "c" * 40
    adapter = kind == "adapter"
    expected = f"sft-training@{revision}" if adapter else f"e4-q4@{revision}"
    run = RUN.model_copy(
        update={
            "run_id": "e4-q4",
            "stage": "sft" if adapter else "export",
            "revision": RUN.revision if adapter else revision,
            "adapter": expected if adapter else None,
        }
    )
    monkeypatch.setattr("temper_eval.runner.load_matrix", lambda matrix: [run])
    monkeypatch.setattr(cli, "_suite", lambda config: SUITE)
    root = f"/models/{expected}-stale"

    def respond(request):
        if request.url.path == "/v1/models":
            card = {"id": run.run_id, "root": root, "owned_by": kind}
            return httpx.Response(200, json={"data": [card]})
        assert request.url.path == "/props"
        return httpx.Response(200, json={"model_path": f"{root}/e4-q4.gguf"})

    def endpoint(cls, **options):
        return cls("http://host/v1", run.run_id, transport=httpx.MockTransport(respond), **options)

    monkeypatch.setattr(ChatEndpoint, "from_environment", classmethod(endpoint))
    args = ("run", "--run-id", run.run_id, "--limit", "1")
    for extra in ((), ("--resume",)):
        refused = invoke(*args, *extra)
        assert refused.exit_code == 2 and "expected weights" in refused.output
    path = store_path(tmp_path / "store", run, SUITE)
    assert not path.exists() or not ResultStore(path, run.identity(SUITE)).rows()
    root = f"/models/{expected}"
    monkeypatch.setattr(
        "temper_eval.runner.endpoint_policies", lambda *args: lambda *args: Oracle()
    )
    accepted = invoke(*args, "--resume")
    assert accepted.exit_code == 1 and '"completed": 1' in accepted.output


def test_a_conversation_that_outgrows_the_context_is_a_wrong_answer(tmp_path):
    """Every retry would end the same way, and one missing attempt blocks the whole scorecard."""
    results = store(tmp_path)
    refusal = {"error": {"message": "This model's maximum context length is 16384 tokens."}}

    async def run():
        transport = httpx.MockTransport(lambda request: httpx.Response(400, json=refusal))
        async with ChatEndpoint("http://host/v1", RUN.run_id, transport=transport) as endpoint:
            policies = endpoint_policies(endpoint, RUN.family)
            return await score(RUN, SUITE, ROOT, results, policies, limit=5)

    progress = asyncio.run(run())
    assert progress.completed == 5
    assert {(row.success, row.termination) for row in results.rows()} == {
        (False, "malformed_reply")
    }
