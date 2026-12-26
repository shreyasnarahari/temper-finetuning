"""Raw Gemma 4 replies with the exact message or error that each must give.

These were written by hand after the official template. No teacher has been served yet, so none was
captured. `temper-engine` stores every raw turn; add real ones here after the first live batch.
"""

import json
from pathlib import Path

import pytest
from temper_engine.parsers import parse_reply
from temper_sandbox.core.errors import MalformedReplyError

CASES = [
    json.loads(line)
    for line in (Path(__file__).parent / "fixtures/gemma_raw.jsonl").open(encoding="utf-8")
]


def test_there_are_enough_examples():
    assert len(CASES) >= 20
    assert len({case["name"] for case in CASES}) == len(CASES)


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_raw_reply(case):
    if "error" in case:
        with pytest.raises(MalformedReplyError, match=case["error"]) as caught:
            parse_reply("gemma4", case["raw"])
        assert caught.value.raw == case["raw"]
        return
    reply = parse_reply("gemma4", case["raw"])
    calls = [[call.name, call.arguments] for call in reply.tool_calls]
    found = {"content": reply.content, "calls": calls, "thinking": reply.thinking}
    assert found == {"thinking": None, "calls": [], "content": None, **case["message"]}
    for made, expected in zip(calls, case["message"].get("calls", []), strict=True):
        types = [type(value) for value in made[1].values()]
        assert types == [type(value) for value in expected[1].values()]
