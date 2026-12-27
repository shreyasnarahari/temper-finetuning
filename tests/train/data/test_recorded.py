"""Token IDs recorded from the real tokenizers, readable without them."""

import json

import pytest
from conversations import CASES
from temper_engine.parsers import parse_reply
from temper_train.data.families import load_specs, open_family
from trainkit import FAMILIES, FILES, REAL, RENDERED, render_real

SPECS = load_specs(FAMILIES)


@pytest.fixture(scope="module")
def recorded():
    return json.loads(RENDERED.read_text("utf-8"))


@pytest.mark.parametrize("name", sorted(FILES))
def test_the_record_belongs_to_the_pinned_files(recorded, name):
    spec, entry = SPECS[name], recorded[name]
    assert entry["digests"]["vocabulary"] == spec.files["tokenizer.json"]
    assert set(entry["cases"]) == set(CASES)
    bos = {case["input_ids"][0] for case in entry["cases"].values()}
    assert len(bos) == 1
    assert all(case["input_ids"].count(*bos) == 1 for case in entry["cases"].values())


@pytest.mark.parametrize("name", sorted(FILES))
def test_the_recorded_targets_are_the_calls_of_the_conversation(recorded, name):
    spec = SPECS[name]
    for case, entry in recorded[name]["cases"].items():
        replies = [message for message in CASES[case] if message.role == "assistant"]
        assert len(entry["spans"]) == len(replies)
        rows = zip(replies, entry["supervised_text"], entry["calls"], strict=True)
        for reply, text, calls in rows:
            assert text.endswith(spec.terminators)
            wanted = [[call.name, call.arguments] for call in reply.tool_calls]
            parsed = parse_reply(spec.parser, text)
            assert [[c.name, c.arguments] for c in parsed.tool_calls] == calls == wanted


@pytest.mark.parametrize("name", sorted(FILES))
def test_the_real_tokenizer_still_gives_the_record(recorded, name):
    if not (REAL / name).is_dir():
        pytest.skip("the real tokenizer is not on this machine")
    open_family(SPECS[name], REAL / name)
    assert render_real(name) == recorded[name]
