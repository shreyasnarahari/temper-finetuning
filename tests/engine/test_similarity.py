import shutil
from pathlib import Path

import pytest

pytest.importorskip("datasketch", reason="needs the engine group")

from enginekit import ROOT, evaluation
from temper_engine.overlap import EvaluationMismatchError, load_evaluation
from temper_engine.similarity import NO_CALLS, DuplicateIndex, calls_hash
from temper_engine.text import jaccard, shingles, tokens, windows, words
from temper_sandbox.core.hashing import stable_hash
from temper_sandbox.core.identity import sandbox_hash
from temper_sandbox.core.records import Message, Task, ToolCall
from temper_sandbox.core.rng import make_rng
from temper_sandbox.core.scripted import to_message
from temper_sandbox.core.storage import read_jsonl
from temper_sandbox.domains import load_domain

SUITES = Path("configs/eval/suites.yaml")
THIRTEEN = "Move the blue crate beside the north gate before nine and tell Priya"
assert len(words(THIRTEEN)) == 13


def user(text):
    return Message(role="user", content=text)


# Text rules


def test_identifiers_and_numbers_stay_whole():
    assert tokens("Roll svc-a-eu back to v1.5, see app/x.py!") == [
        "roll",
        "svc-a-eu",
        "back",
        "to",
        "v1.5",
        "see",
        "app/x.py",
    ]
    assert tokens("ＦＯＯ  Straße") == ["foo", "strasse"]


def test_exact_threshold():
    """17 of 20 shingles is 0.85 and counts. 16 of 20 does not."""
    base = frozenset(f"s{i}" for i in range(17))
    assert jaccard(base, base | {"a", "b", "c"}) == 0.85
    short = frozenset(f"s{i}" for i in range(16))
    assert jaccard(short, short | {"a", "b", "c", "d"}) == 0.80
    assert jaccard(frozenset(), frozenset()) == 1.0


def test_short_texts_are_compared_whole():
    assert shingles("Stop it") == frozenset(["stop it"])
    index = DuplicateIndex(1)
    index.add("a", "Stop it", NO_CALLS)
    assert index.find("stop  IT!", NO_CALLS).winner == "a"
    assert index.find("Stop them", NO_CALLS) is None


# Duplicates


def instruction_pair(shared, extra):
    """Two texts whose shingle sets have the given intersection and total difference."""
    base = [f"w{i}" for i in range(shared + 2)]
    return " ".join(base), " ".join([*base, *(f"x{i}" for i in range(extra))])


def test_the_index_uses_the_exact_value():
    calls = stable_hash(["same"])
    for shared, extra, found in ((17, 3, True), (16, 4, False)):
        index = DuplicateIndex(1)
        first, second = instruction_pair(shared, extra)
        assert jaccard(shingles(first), shingles(second)) == shared / 20
        index.add("first", first, calls)
        assert (index.find(second, calls) is not None) is found


def test_similar_tasks_with_different_targets_both_stay():
    ops = load_domain("ops")
    found = {}
    for seed in range(400):
        compiled = ops.compiled("restore_flag", seed)
        calls = calls_hash([to_message(ops, turn) for turn in compiled.golden])
        for other, other_calls in found.values():
            if calls != other_calls and jaccard(shingles(compiled.instruction), other) >= 0.85:
                index = DuplicateIndex(1)
                index.add("a", compiled.instruction, calls)
                assert index.find(compiled.instruction, other_calls) is None
                return
        found[seed] = (shingles(compiled.instruction), calls)
    pytest.fail("no similar pair in this template")


def test_no_call_rows_are_compared_by_their_question():
    index = DuplicateIndex(1)
    index.add("region", "Which of the two regions should be rolled back for change 1234?", NO_CALLS)
    index.add("owner", "The ticket has no owner, please assign it to somebody.", NO_CALLS)
    assert index.find("Turn off the banner, change 99 is approved.", NO_CALLS) is None
    again = index.find("which of the two regions should be rolled back for change 1234", NO_CALLS)
    assert (again.winner, again.method) == ("region", "exact_text")
    assert index.same_calls(NO_CALLS) == []


def test_equal_calls_under_another_request_are_reported_not_dropped():
    index, calls = DuplicateIndex(1), stable_hash(["get_flag"])
    index.add("a", "Is the banner flag on or off at the moment?", calls)
    assert index.find("Tell me the state of the banner.", calls) is None
    assert index.same_calls(calls) == ["a"]


def test_call_hash_ignores_ids_and_key_order():
    def made(identifier, arguments):
        calls = [ToolCall(id=identifier, name="a.b", arguments=arguments)]
        return [Message(role="assistant", tool_calls=calls)]

    first = calls_hash(made("call_1_0", {"x": 1, "y": 2}))
    assert first == calls_hash(made("other", {"y": 2, "x": 1}))
    assert first != calls_hash(made("call_1_0", {"x": 1, "y": "2"}))
    assert calls_hash([]) == NO_CALLS


def test_the_approximate_search_agrees_with_comparing_everything():
    rng = make_rng(5, "similarity")
    vocabulary = [f"w{i}" for i in range(60)]
    texts = []
    for _ in range(60):
        base = rng.choices(vocabulary, k=rng.randint(8, 40))
        texts.append(base)
        for _ in range(4):
            near = list(base)
            for _ in range(rng.randint(0, 2)):
                near[rng.randrange(len(near))] = rng.choice(vocabulary)
            texts.append(near)
    index, kept, pairs = DuplicateIndex(1), [], 0
    for number, text in enumerate(map(" ".join, texts)):
        parts = shingles(text)
        exact = next((name for name, other in kept if jaccard(parts, other) >= 0.85), None)
        match = index.find(text, NO_CALLS)
        assert (match.winner if match else None) == exact
        pairs += exact is not None
        if match is None:
            index.add(str(number), text, NO_CALLS)
            kept.append((str(number), parts))
    assert pairs > 60


# Evaluation text


@pytest.mark.parametrize(
    "text",
    [
        THIRTEEN,
        f"Please: {THIRTEEN.upper()}!!",
        "Move the blue crate,\n beside   the north-gate; before nine (and) tell Priya",
    ],
)
def test_thirteen_shared_words_are_found_in_any_dress(text):
    index = evaluation(THIRTEEN)
    assert [hit.kind for hit in index.hits([user(text)])] == ["window"]


def test_twelve_shared_words_are_allowed():
    twelve = " ".join(words(THIRTEEN)[:12])
    assert windows(twelve) == set()
    assert evaluation(THIRTEEN).hits([user(f"{twelve} Omar instead")]) == []


def test_every_part_of_a_conversation_is_searched():
    index = evaluation(THIRTEEN)
    calls = [ToolCall(id="c", name="a.b", arguments={"note": [{"text": THIRTEEN}]})]
    for message in (
        Message(role="assistant", tool_calls=calls),
        Message(role="assistant", content="x", thinking=THIRTEEN),
        Message(role="tool", content=f'{{"body": "{THIRTEEN}"}}', tool_call_id="c"),
        Message(role="system", content=THIRTEEN),
    ):
        assert index.hits([message]), message.role


def test_short_instructions_match_whole_requests_only():
    index = evaluation("Get weather of Ha Noi for me")
    assert [h.kind for h in index.hits([user("get weather of Ha Noi, for me")])] == [
        "short_instruction"
    ]
    assert index.hits([user("Please get weather of Ha Noi for me")]) == []


def test_the_index_covers_every_recorded_instruction():
    index = load_evaluation(ROOT, SUITES, sandbox_hash())
    assert (index.count, index.suite_id) == (5933, "m1-6da401818bd9")
    for name in ("dev", "test", "heldout"):
        for task in read_jsonl(ROOT / f"configs/eval/tasks/{name}.jsonl", Task)[::20]:
            assert index.hits([user(task.instruction)]), task.task_id


def test_changed_evaluation_files_are_refused(tmp_path):
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    with (tmp_path / "configs/eval/tasks/dev.jsonl").open("a") as handle:
        handle.write("\n")
    with pytest.raises(EvaluationMismatchError, match=r"dev\.jsonl differs"):
        load_evaluation(tmp_path, SUITES, sandbox_hash())
    with pytest.raises(EvaluationMismatchError, match="sandbox changed"):
        load_evaluation(ROOT, SUITES, "0" * 64)


def test_the_digest_covers_the_text():
    assert evaluation("a").digest != evaluation("b").digest
