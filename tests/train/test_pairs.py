"""05B: which branch is preferred, where the branches part, and what is scored."""

import json
from itertools import count

import pytest
from policykit import (
    NOTHING,
    PARENT,
    CutOff,
    Malformed,
    fill,
    four_branches,
    imported,
    triage,
)
from temper_engine.dataset import FileEntry, read_manifest, read_shard
from temper_engine.overlap import EvaluationIndex
from temper_sandbox.core.errors import PolicyTransportError
from temper_sandbox.core.records import Message, ToolCall
from temper_train.data import pairs
from temper_train.data.masking import IGNORE
from temper_train.data.policy_samples import report
from temper_train.data.rows import MixError
from trainkit import real_family, toy_families

CONTEXT = 100_000  # the test tokenizer writes one token per byte


@pytest.fixture(scope="module")
def families(tmp_path_factory):
    return toy_families(tmp_path_factory.mktemp("families"))


@pytest.fixture(scope="module")
def family(families):
    return families["ministral-3-14b"]


NUMBERS = count()


def built(tmp_path, family, *tasks, evaluation=NOTHING, rounds=1, **options):
    scripts = {task.task_id: (task, slots) for task, slots in tasks}
    path = tmp_path / f"{next(NUMBERS)}.sqlite"
    store = fill(path, scripts, rounds=rounds, retries=2)
    settings = {"context": CONTEXT, **options}
    return pairs.from_samples(store, evaluation, family, **settings), store


def names(store, task):
    """Trajectory ID to slot number."""
    return {
        envelope.trajectory.traj_id: slot.number
        for slot, envelope in store.attempts().items()
        if slot.task_id == task.task_id
    }


def edges(found, store, task):
    slots = names(store, task)
    return [(*(slots[i] for i in row.parent_ids), row.pair.reason) for row in found.rows]


def test_the_triage_example_gives_the_near_miss_and_the_shorter_path(tmp_path, family):
    task, scripts = four_branches()
    found, store = built(tmp_path, family, (task, scripts))
    assert edges(found, store, task) == [(0, 1, "success_vs_fail"), (0, 2, "fewer_steps")]
    assert [row.rule for row in found.rows] == [
        "success_over_failure",
        "same_result_in_fewer_steps",
    ]
    assert found.dropped["over_the_cap"] == 3, "the syntax failure is among the pairs left over"
    near, shorter = found.rows
    # The search and its results are shared context, and both branches keep their own results.
    assert near.decision_index == 1
    assert [m.role for m in near.pair.prompt] == ["system", "user", "assistant", "tool", "tool"]
    assert [m.role for m in near.pair.chosen] == ["assistant", "tool", "tool", "assistant"]
    assert near.pair.chosen[0].tool_calls[1] != near.pair.rejected[0].tool_calls[1]
    assert [m.role for m in shorter.pair.rejected][:2] == ["assistant", "tool"]
    assert near.lineage["parent"] == PARENT and near.lineage["sampling"]["temperature"] == 0.8


def test_pair_ids_do_not_depend_on_the_order_of_arrival(tmp_path, family):
    task, scripts = four_branches()
    first, store = built(tmp_path, family, (task, scripts))
    branches = [pairs.Branch.of(envelope) for envelope in store.attempts().values()]
    ranked = pairs.compare_all(branches, pairs.Counter())
    again = pairs.compare_all(branches[::-1], pairs.Counter())
    assert [c.pair_id for c in ranked] == [c.pair_id for c in again]
    chosen, untried = pairs.pick(again, 2)
    assert [row.pair.pair_id for row in first.rows] == [c.pair_id for c in chosen]
    assert untried == 3


def test_a_transport_failure_never_becomes_a_rejected_answer(tmp_path, family):
    task, scripts = four_branches()
    shared = [scripts[0], scripts[2], scripts[1], [PolicyTransportError("HTTP 503")]]
    waiting, _ = built(tmp_path, family, (task, shared))
    assert waiting.rows == [] and waiting.dropped["task_with_an_open_slot"] == 1
    found, store = built(tmp_path, family, (task, shared), rounds=3)
    assert edges(found, store, task) == [(0, 2, "success_vs_fail"), (0, 1, "fewer_steps")]


def test_identical_attempts_and_plain_failures_give_nothing(tmp_path, family):
    task, scripts = four_branches()
    same, _ = built(tmp_path, family, (task, [scripts[0]] * 4))
    assert same.rows == [] and same.dropped["identical_attempt"] == 3
    first = scripts[0][0]
    failures = [[first, "Done."], [first, "It is done."], ["No."], ["I cannot do this."]]
    bad, _ = built(tmp_path, family, (task, failures))
    assert bad.rows == [] and bad.dropped["both_failed"] == 6


def test_restraint_is_labelled_apart_from_other_successes(tmp_path, family):
    _, task, compiled = triage("missing_owner")
    (question,) = compiled.golden
    calls = next(p.turns for p in compiled.wrong if p.name == "calls_a_tool")
    scripts = [[question], list(calls), ["I will do that."], ["Please wait."]]
    found, store = built(tmp_path, family, (task, scripts))
    assert edges(found, store, task)[0] == (0, 1, "no_call")
    assert found.rows[0].rule == "restraint_over_call" and found.rows[0].mode == "unneeded_call"
    assert len(found.rows) == 2
    assert len({row.mode for row in found.rows}) == 2


def test_a_malformed_reply_is_trained_on_only_as_it_was_written(tmp_path, family):
    task, scripts = four_branches()
    first = scripts[0][0]
    raw = '[TOOL_CALLS]triage__assign[ARGS]{"ticket_id":'
    only = [scripts[0], [first, Malformed(raw)], [first, CutOff(raw + "1")], scripts[0]]
    found, _ = built(tmp_path, family, (task, only))
    (row,) = found.rows
    assert row.malformed and row.mode == "malformed_reply"
    example = pairs.tokenize_row(family, row)
    ((start, end),) = example.rejected.spans
    text = family.tokenizer.decode(example.rejected.input_ids[start:end], skip_special_tokens=False)
    assert text == raw + "</s>"
    assert found.dropped["rejected_reply_was_cut_off"] == 1
    for bad in (" " + raw, raw + "[INST]", raw + "</s>x"):
        odd, _ = built(tmp_path, family, (task, [scripts[0], [first, Malformed(bad)]] * 2))
        assert odd.rows == []
        assert odd.dropped["unrenderable:malformed_reply_is_not_trainable"] == 1


@pytest.mark.parametrize("name", ["ministral-3-14b", "gemma-4-e4b", "gemma-4-31b"])
def test_both_masks_ignore_exactly_the_shared_prefix(tmp_path, families, name):
    task, scripts = four_branches()
    scripts[3] = ["I did it."]  # Gemma would need its own malformed syntax
    found, _ = built(tmp_path, families[name], (task, scripts))
    for row in found.rows:
        example = pairs.tokenize_row(families[name], row)
        assert row.tokens == example.counts
        left, right = example.chosen, example.rejected
        assert left.input_ids[: example.prompt] == right.input_ids[: example.prompt]
        for branch, messages in ((left, row.pair.chosen), (right, row.pair.rejected)):
            assert set(branch.labels[: example.prompt]) == {IGNORE}
            assert branch.labels[example.prompt] != IGNORE
            replies = sum(message.role == "assistant" for message in messages)
            assert len(branch.spans) == replies
            scored = {i for start, end in branch.spans for i in range(start, end)}
            assert {i for i, label in enumerate(branch.labels) if label != IGNORE} == scored
            text = families[name].tokenizer.decode(
                [t for t, label in zip(branch.input_ids, branch.labels, strict=True) if label < 0],
                skip_special_tokens=False,
            )
            for message in messages:
                if message.role == "tool":
                    assert message.content[:20] in text, "tool results are context, not targets"


def test_length_is_a_limit_and_never_a_cut(tmp_path, family):
    task, scripts = four_branches()
    found, _ = built(tmp_path, family, (task, scripts))
    longest = max(row.tokens["longest_branch"] for row in found.rows)
    fits, _ = built(tmp_path, family, (task, scripts), context=longest)
    assert len(fits.rows) == 2
    tight, _ = built(tmp_path, family, (task, scripts), context=longest - 1)
    assert tight.dropped["too_long"] >= 1
    assert all(row.tokens["longest_branch"] < longest for row in tight.rows)


def _filler(family, words):
    """A pair whose branches have exactly this many tokens."""
    prompt = [Message(role="user", content="x" * words)]
    return pairs.tokenize(
        family,
        prompt,
        [Message(role="assistant", content="a")],
        [Message(role="assistant", content="b")],
        [],
    )


def test_the_limit_of_4096_tokens_is_inclusive(family):
    base = _filler(family, 1).longest - 1
    assert _filler(family, 4096 - base).longest == 4096
    assert _filler(family, 4097 - base).longest == 4097


def test_another_start_is_another_group(tmp_path, family):
    task, scripts = four_branches()
    _, store = built(tmp_path, family, (task, scripts))
    good, bad, *_ = store.attempts().values()
    dropped = pairs.Counter()
    other = bad.model_copy(deep=True)
    other.trajectory.messages[0].content = "You are somebody else."
    assert pairs.compare_all([pairs.Branch.of(good), pairs.Branch.of(bad)], dropped)
    assert not pairs.compare_all([pairs.Branch.of(good), pairs.Branch.of(other)], dropped)
    assert dropped["different_start"] == 1


def test_a_changed_record_is_refused(tmp_path, family):
    task, scripts = four_branches()
    _, store = built(tmp_path, family, (task, scripts))
    envelope = next(iter(store.attempts().values())).model_copy(deep=True)
    envelope.trajectory.messages[3].content = '{"forged":true}'
    with pytest.raises(MixError, match="does not replay"):
        pairs.Branch.of(envelope)


def test_no_decision_is_shared_when_one_branch_continues_the_other():
    user = Message(role="user", content="x")
    call = Message(role="assistant", tool_calls=[ToolCall(id="call_1_0", name="a.b", arguments={})])
    with pytest.raises(ValueError, match="continues the other"):
        pairs.shared_prefix([user, call], [user, call])
    result = Message(role="tool", content="1", tool_call_id="call_1_0", name="a.b")
    with pytest.raises(ValueError, match="did not write"):
        pairs.shared_prefix(
            [user, call, result], [user, call, result.model_copy(update={"content": "2"})]
        )


# Imports


def test_imported_preferences_keep_their_source_and_claim_nothing(family):
    records = [imported(1), imported(2, "call", "text"), imported(3, "ask", "text")]
    found = pairs.from_imports(records, NOTHING, family, context=CONTEXT, count=2, seed=1)
    assert len(found.rows) == 2 and found.dropped["over_the_cap"] == 1
    every = pairs.from_imports(records, NOTHING, family, context=CONTEXT, count=9, seed=1)
    reasons = {row.mode: row.pair.reason for row in every.rows}
    assert reasons == {
        "clarify_over_call": "no_call",
        "call_over_direct": "operator",
        "clarify_over_direct": "operator",
    }
    assert {row.rule for row in every.rows} == {"preferred_by_the_source"}
    assert {row.license for row in every.rows} == {"CC-BY-4.0"}


def test_imported_pairs_from_a_prohibited_generator_are_dropped(family):
    clean = imported(1)
    banned = clean.model_copy(
        update={"lineage": clean.lineage.model_copy(update={"generators": ["Qwen/Qwen3"]})}
    )
    found = pairs.from_imports(
        [banned, imported(2)], NOTHING, family, context=CONTEXT, count=2, seed=1
    )
    assert [row.pair.task_id for row in found.rows] == ["when2call/train_pref/00002"]
    assert found.dropped["prohibited_generator"] == 1


def test_imports_stay_a_minority():
    assert pairs.import_quota(4000, 2000, 1 / 3) == 2000
    assert pairs.import_quota(1000, 2000, 1 / 3) == 500
    assert pairs.import_quota(1000, 2000, 0) == 0


def test_a_version_records_its_sources_and_is_written_once(tmp_path, family):
    task, scripts = four_branches()
    policy, store = built(tmp_path, family, (task, scripts))
    public = pairs.from_imports([imported(1)], NOTHING, family, context=CONTEXT, count=1, seed=1)
    options = {
        "version": "dpo-v1",
        "seed": 3407,
        "parents": {"dataset": "v0.1"},
        "sampled": report(store),
        "wanted": 6000,
    }
    document = pairs.write(policy, public, tmp_path / "v", **options)
    summary = document["summary"]
    assert summary["sources"] == {"policy": 2, "when2call": 1}
    assert summary["shortfall"] == 5997 and summary["pairs_per_100_tasks"] == 200.0
    assert summary["dropped"]["policy"]["over_the_cap"] == 3
    scopes = {f["source"]: f["verification_scope"] for f in document["files"]}
    assert scopes == {"policy": "sandbox", "when2call": "structural"}
    assert not any(f["public"] for f in document["files"])

    rows, order = pairs.read_pairs(tmp_path / "v")
    assert order == summary["order_sha256"] and len(rows) == 3
    assert {row.pair.pair_id for row in rows} == {
        row.pair.pair_id for row in (*policy.rows, *public.rows)
    }
    public_text = json.dumps(pairs.public_report(document, rows))
    assert task.task_id in public_text and "weather" not in public_text
    assert task.instruction not in public_text
    with pytest.raises(MixError, match="written once"):
        pairs.write(policy, public, tmp_path / "v", **options)
    entry = FileEntry.model_validate(read_manifest(tmp_path / "v")["files"][0])
    assert read_shard(tmp_path / "v", entry) == policy.rows
    (tmp_path / "v" / pairs.ORDER).write_text("x\n", "utf-8")
    with pytest.raises(MixError, match="differs from its manifest"):
        pairs.read_pairs(tmp_path / "v")


def test_evaluation_text_and_prohibited_parents_are_kept_out(tmp_path, family):
    task, scripts = four_branches()
    seen = EvaluationIndex([("suite", "1", task.instruction)])
    found, store = built(tmp_path, family, (task, scripts), evaluation=seen)
    assert found.rows == [] and found.dropped["overlaps_evaluation"] == 5
    banned = store.schedule.model_copy(update={"parent": "Qw" + "en/x"})
    store.schedule = banned
    with pytest.raises(MixError, match="may not be used"):
        pairs.from_samples(store, NOTHING, family, context=CONTEXT)


def test_a_real_tokenizer_keeps_triage_pairs_well_below_the_limit(tmp_path):
    real = real_family("ministral-3-14b")
    if real is None:
        pytest.skip("the real tokenizer is not on this machine")
    task, scripts = four_branches()
    found, _ = built(tmp_path, real, (task, scripts), context=4096)
    assert len(found.rows) == 2
    assert all(row.tokens["longest_branch"] < 2500 for row in found.rows)
