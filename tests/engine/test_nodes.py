"""Verification, critique and proposals on single episodes and small ledgers."""

import asyncio
import json

import pytest

pytest.importorskip("langgraph", reason="needs the engine group")

from enginekit import TASK_A, campaign, evaluation, opened, play, served
from temper_engine.engine import Engine
from temper_engine.nodes.critique import entity_ids, findings
from temper_engine.nodes.propose import (
    Planner,
    _fresh,
    draw,
    routed,
    stop_reason,
    template_behaviors,
)
from temper_engine.nodes.verify import judge
from temper_engine.quotas import Population, Row, observed
from temper_engine.scripted import ScriptedSampler
from temper_engine.store import Ledger
from temper_sandbox.core.domain import call
from temper_sandbox.core.episode import replay, run_attempt
from temper_sandbox.core.errors import UnusableSeedError
from temper_sandbox.core.records import Message
from temper_sandbox.core.rng import make_rng
from temper_sandbox.core.scripted import ScriptedPolicy, to_message
from temper_sandbox.domains import TRAINING_DOMAINS, load_domain

OPS = load_domain("ops")


def episode(domain, template, seed, turns=None):
    task = domain.task(template, seed, "train")
    turns = turns or domain.compiled(template, seed).golden
    policy = ScriptedPolicy.of(domain, turns)
    return asyncio.run(run_attempt(task, domain, policy, source="teacher"))


def changed(envelope, edit):
    """The envelope after someone edited its JSON."""
    values = json.loads(envelope.model_dump_json())
    edit(values)
    return type(envelope).model_validate(values)


# Verify


def golden():
    return episode(OPS, "rollback_one", 101)


def test_a_clean_episode_is_judged_from_its_replay():
    envelope = golden()
    found = judge(envelope, envelope.task)
    assert found["disposition"] is None
    assert found["behaviors"] == ["three_calls"]


def edit_result(values):
    message = next(m for m in values["trajectory"]["messages"] if m["role"] == "tool")
    message["content"] = message["content"].replace("degraded", "healthy")


def edit_verdict(values):
    values["trajectory"]["verdict"]["steps"] += 1


def edit_hash(values):
    values["trajectory"]["sandbox_hash"] = "0" * 64


def edit_instruction(values):
    for task in (values["task"], values["trajectory"]["task"]):
        task["instruction"] += " Hurry."


def drop_reply(values):
    messages = values["trajectory"]["messages"]
    messages.remove(next(m for m in messages if m["role"] == "tool"))


def move_split(values):
    for task in (values["task"], values["trajectory"]["task"]):
        task["split"] = "test"


@pytest.mark.parametrize(
    ("edit", "reason"),
    [
        (edit_result, "replay_differs:call_1_0"),
        (edit_verdict, "replay_differs:verdict"),
        (edit_hash, "sandbox_hash_mismatch"),
        (edit_instruction, "task_differs_from_proposal"),
        (drop_reply, "transcript"),
        (move_split, "split"),
    ],
)
def test_tampering_quarantines_the_row(edit, reason):
    envelope = golden()
    found = judge(changed(envelope, edit), envelope.task)
    assert found["disposition"] == "quarantined"
    assert found["reasons"][0].startswith(reason)


def edit_provenance(values):
    values["trajectory"]["source"] = "policy"
    values["trajectory"]["license"] = ""


def edit_qwen(values):
    from temper_sandbox.core.episode import trajectory_id

    values["trajectory"]["model_id"] = "Qwen/Qwen3"
    values["model_id"] = "Qwen/Qwen3"
    values["trajectory"]["traj_id"] = trajectory_id(
        values["task"]["task_id"], "Qwen/Qwen3", values["sample_index"]
    )


def edit_traj_id(values):
    values["trajectory"]["traj_id"] = "0" * 64


def edit_identity(values):
    values["model_id"] = "other-teacher"
    values["sample_index"] = 9


@pytest.mark.parametrize(
    ("edit", "reason"),
    [
        (edit_provenance, "provenance"),
        (edit_qwen, "prohibited_generator"),
        (edit_traj_id, "traj_id_mismatch"),
        (edit_identity, "model_id_mismatch"),
    ],
)
def test_identity_and_provenance_are_part_of_the_keep_gate(edit, reason):
    envelope = golden()
    found = judge(changed(envelope, edit), envelope.task)
    assert found["disposition"] == "quarantined"
    assert found["reasons"] == [reason]


def test_a_failed_check_is_the_reason():
    compiled = OPS.compiled("rollback_one", 101)
    for wrong in compiled.wrong:
        envelope = episode(OPS, "rollback_one", 101, wrong.turns)
        found = judge(envelope, envelope.task)
        assert found["disposition"] == "verifier_failed"
        assert wrong.check in found["reasons"]


# Critique


@pytest.mark.parametrize("name", TRAINING_DOMAINS)
def test_golden_solutions_pass_and_show_what_their_template_teaches(name):
    """A rule that rejected correct work would silently empty a template."""
    domain = load_domain(name)
    index = evaluation()
    for template in domain.templates:
        for seed in range(3):
            envelope = episode(domain, template, seed)
            assert findings(envelope, domain) == [], envelope.task.task_id
            events = replay(envelope, domain).backend.events
            wanted = set(template_behaviors(name, template))
            assert wanted <= set(observed(envelope.task, events)), envelope.task.task_id
            assert index.hits(envelope.trajectory.messages) == []


def flags(template, turns, seed=101):
    return findings(episode(OPS, template, seed, turns), OPS)


def test_a_recovery_after_an_early_error_is_kept():
    compiled = OPS.compiled("stale_deploy", 101)
    envelope = episode(OPS, "stale_deploy", 101)
    assert '"error"' in envelope.trajectory.messages[3].content
    assert findings(envelope, OPS) == []
    assert envelope.trajectory.verdict.success
    # A malformed first try that is then corrected is a recovery as well.
    first = [call("rollback_deploy", service_id=compiled.golden[0][0].args["service_id"])]
    assert flags("stale_deploy", (first, *compiled.golden)) == []


def test_loops_are_found():
    plan = OPS.compiled("rollback_one", 101).golden
    assert "repeated_call" in flags("rollback_one", (plan[0], *plan))
    spread = (plan[0], plan[1], plan[0], plan[1], plan[0], *plan[2:])
    assert "repeated_call" in flags("rollback_one", spread)


def test_checking_the_same_thing_before_and_after_a_change_is_fine():
    plan = OPS.compiled("rollback_one", 101).golden
    assert flags("rollback_one", (*plan[:3], plan[1], plan[3])) == []


def test_a_lucky_guess_of_an_id_is_not_grounded():
    """The right service, although nothing had shown its ID yet."""
    plan = OPS.compiled("rollback_one", 101).golden
    service = plan[1][0].args["service_id"]
    assert flags("rollback_one", plan[1:]) == [f"ungrounded_id:{service}"]


def test_an_id_in_the_answer_needs_a_source():
    plan = OPS.compiled("flag_value", 101).golden
    other = next(
        key
        for key in sorted(entity_ids(OPS.make_backend(101).initial_state()))
        if key != plan[0][0].args["key"]
    )
    assert flags("flag_value", (plan[0], f"{plan[1]}\nSee also {other}.")) == [
        f"ungrounded_id:{other}"
    ]


def test_private_names_and_markup_are_found():
    plan = OPS.compiled("flag_value", 101).golden
    assert flags("flag_value", (plan[0], f"optimal_steps is 2.\n{plan[1]}")) == [
        "leaked_private_field:optimal_steps"
    ]
    assert flags("flag_value", (plan[0], f"<|channel>\n{plan[1]}")) == ["raw_markup"]


def test_missing_and_unfinished_answers_are_named():
    plan = OPS.compiled("flag_value", 101).golden
    assert flags("flag_value", (plan[0], "")) == ["missing_response"]
    endless = [[call("get_flag", key=f"k{i}")] for i in range(12)]
    assert "unfinished:step_cap" in flags("flag_value", endless)


def test_a_broken_link_is_found_before_anything_else():
    envelope = changed(golden(), drop_reply)
    assert findings(envelope, OPS) == ["broken_call_link"]


# Proposals


def engine_for(config, tmp_path, role="primary"):
    index = evaluation()
    ledger = Ledger(tmp_path / "ledger.sqlite", config.campaign, config.identity(index))
    return Engine(config, ledger, index, ScriptedSampler(), role)


def test_the_same_ledger_proposes_the_same_batch(tmp_path):
    engine = engine_for(campaign(), tmp_path)
    first = draw(engine, 1)
    assert draw(engine, 1) == first
    assert first["rng_before"] != first["rng_after"]
    assert draw(engine, 2)["work"] != first["work"]
    (tmp_path / "other").mkdir()
    assert draw(engine_for(campaign(seed=1), tmp_path / "other"), 1)["work"] != first["work"]


def test_no_task_is_proposed_twice_or_outside_training(tmp_path):
    def look(run):
        rows = run.engine.ledger._all("SELECT document FROM proposals")
        return [w["task"] for (text,) in rows for w in json.loads(text)["work"]]

    _, tasks = play(campaign(), tmp_path, look)
    assert len({task["task_id"] for task in tasks}) == len(tasks)
    assert {task["split"] for task in tasks} == {"train"}
    assert "pr_review" not in {task["domain"] for task in tasks}


def test_deficits_steer_the_choice(tmp_path):
    engine = engine_for(campaign(proposal_batch_size=40), tmp_path)
    work = draw(engine, 1)["work"]
    names = [f"{w['task']['domain']}/{w['task']['template']}" for w in work]
    covered = {b for name in names for b in template_behaviors(*name.split("/"))}
    assert covered == set(engine.config.quotas.minimum)
    policies = [w["task"]["call_policy"] for w in work]
    assert policies.count("no_call") >= 3 and policies.count("clarify") >= 2


def test_reserved_slots_are_offered_to_scarce_templates_only(tmp_path):
    engine = engine_for(campaign(), tmp_path)
    all_three = ("parallel", "three_calls", "error_recovery")
    rows = [Row(f"r{i}", f"x/{i}", all_three) for i in range(15)]
    population = Population(rows, 20, engine.config.quotas)
    assert population.deficits() == {"no_call": 3, "clarify": 2}
    planner = Planner(engine, population, make_rng(1, "t"))
    chosen = [planner.next(set()) for _ in range(5)]
    assert all(
        set(template_behaviors(*name.split("/"))) & {"no_call", "clarify"} for name in chosen
    )


def test_evaluation_wording_is_skipped_at_the_source(tmp_path):
    config = campaign(domains=["ops"], target_verified=20)
    engine = engine_for(config, tmp_path)
    texts = [w["task"]["instruction"] for w in draw(engine, 1)["work"]]
    engine.evaluation = evaluation(*texts)
    again = [w["task"]["instruction"] for w in draw(engine, 1)["work"]]
    assert not set(texts) & set(again)


# Routing between teachers


def routed_campaign():
    return campaign(
        teacher=served(served_name="small"),
        fallback=served(served_name="large", model="google/gemma-4-31B-it"),
        reviewer="human",
        routing={"below": 0.3, "after_scored": 6},
        tasks=None,
    )


class Weak(ScriptedSampler):
    """Never solves one template."""

    def _turns(self, task, sample_index, seed):
        compiled = load_domain(task.domain).compiled(task.template, task.seed)
        if task.template == "rollback_one":
            return compiled.wrong[0].turns
        return compiled.golden


def test_a_template_moves_after_enough_scored_failures(tmp_path):
    engine = engine_for(routed_campaign(), tmp_path)
    task = OPS.task("rollback_one", 0, "train")
    model = engine.config.teacher.model_id
    for seed in range(2):
        for index in range(3):
            assert routed(engine) == set()
            task = OPS.task("rollback_one", seed, "train")
            turns = Weak()._turns(task, index, 0)
            policy = ScriptedPolicy([to_message(OPS, turn) for turn in turns])
            envelope = asyncio.run(
                run_attempt(task, OPS, policy, model_id=model, sample_index=index)
            )
            engine.ledger.record_attempt(engine.key(task.task_id, index), envelope, 0.3, 1)
    assert routed(engine) == {"ops/rollback_one"}
    population = engine.population()
    assert "ops/rollback_one" not in Planner(engine, population, make_rng(1, "t")).names
    engine.role = "fallback"
    assert Planner(engine, population, make_rng(1, "t")).names == ["ops/rollback_one"]


def test_a_batch_waits_for_the_teacher_it_was_proposed_to(tmp_path):
    config = routed_campaign()

    async def go():
        async with opened(config, tmp_path) as run:
            run.engine.ledger.save_proposal(draw(run.engine, 1))
            run.engine.role = "fallback"
            with pytest.raises(ValueError, match="waiting for the primary teacher"):
                await run.run()

    asyncio.run(go())


# Stopping


def test_limits_end_a_campaign_with_a_report(tmp_path):
    limits = {"max_attempts": 24, "max_output_tokens": 10**6, "stale_batches": 10}
    outcome, _ = play(campaign(limits=limits), tmp_path)
    assert outcome.status == "attempt_limit"
    assert outcome.detail["accepted"] < outcome.detail["target"]
    assert outcome.detail["deficits"]


def test_batches_without_progress_end_a_campaign(tmp_path):
    limits = {"max_attempts": 1000, "max_output_tokens": 10**6, "stale_batches": 2}

    class Hopeless(ScriptedSampler):
        def _turns(self, task, sample_index, seed):
            compiled = load_domain(task.domain).compiled(task.template, task.seed)
            return compiled.wrong[0].turns

    outcome, _ = play(campaign(limits=limits), tmp_path, sampler=Hopeless())
    assert (outcome.status, outcome.batches) == ("no_progress", 2)
    assert outcome.detail["reasons"]["verifier_failed"]["finished"] == 48


def test_a_dead_endpoint_stops_the_run_and_its_tasks_are_asked_again(tmp_path):
    config = campaign(infrastructure_retries=1)
    outcome, before = play(config, tmp_path, sampler=ScriptedSampler(0, outages=1))
    assert (outcome.status, outcome.batches) == ("endpoint_unavailable", 1)
    assert before["dispositions"] == {"infrastructure_failure": 24}

    def look(run):
        return run.engine.ledger.usage(), run.engine.ledger.totals()

    outcome, (usage, totals) = play(config, tmp_path, look, sampler=ScriptedSampler(0, 0))
    assert outcome.status == "complete"
    assert usage["repeated_launches"] == 24
    assert "infrastructure_failure" not in totals


def test_a_token_limit_applies(tmp_path):
    limits = {"max_attempts": 1000, "max_output_tokens": 50, "stale_batches": 2}
    outcome, _ = play(campaign(limits=limits), tmp_path)
    assert (outcome.status, outcome.batches) == ("token_limit", 1)


def test_an_untouched_campaign_has_no_stop_reason(tmp_path):
    assert stop_reason(engine_for(campaign(), tmp_path)) is None


def test_model_text_in_a_user_message_is_no_finding():
    """Rules read what the assistant wrote, not what it was given."""
    envelope = changed(
        golden(),
        lambda values: values["trajectory"]["messages"].insert(
            2, json.loads(Message(role="user", content="[INST] optimal_steps").model_dump_json())
        ),
    )
    assert findings(envelope, OPS) == []
    assert envelope.task.task_id == TASK_A


def test_a_seed_without_a_fair_task_is_skipped(tmp_path):
    """It used to end the campaign, and every resume drew the same seed again."""
    coding, broken = load_domain("coding"), 20103
    with pytest.raises(UnusableSeedError, match="no near miss"):
        coding.task("read_two_files", broken, "train")

    class Seeds:
        def __init__(self, *drawn):
            self.drawn = list(drawn)

        def randrange(self, start, stop):
            return self.drawn.pop(0)

    async def go():
        async with opened(campaign(), tmp_path) as run:
            return _fresh(run.engine, "coding/read_two_files", Seeds(broken, broken, 7), set())

    assert asyncio.run(go()).task_id == "coding/read_two_files/7"
