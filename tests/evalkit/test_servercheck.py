"""The live check against stand-ins for vLLM and llama-server that render with our own code."""

import asyncio
import json
import re
from functools import partial

import httpx
import pytest
from canonical import document as canonical_document
from canonical import dump
from support import ROOT
from temper_engine.llm import ChatEndpoint, EndpointError
from temper_engine.wire import canonical_name
from temper_eval import servercheck
from temper_sandbox.core.records import Message, ToolCall, ToolSpec
from temper_train.data.families import TextFamily, load_specs
from temper_train.data.render import inference_prompt
from trainkit import real_family, toy_families

NAME = "ministral-3-14b"
HINT = "\n\nTool calling is disabled for this response."


@pytest.fixture(scope="module")
def family(tmp_path_factory) -> TextFamily:
    """The real template with a byte tokenizer, so that this also runs without the real files."""
    return toy_families(tmp_path_factory.mktemp("families"))[NAME]


@pytest.fixture
def check(family):
    return partial(_check, family)


def canonical(body):
    """What the wire format said, as our own records."""
    messages, numbers = [], {}
    for row in body["messages"]:
        calls = []
        for call in row.get("tool_calls", ()):
            step, index = int(call["id"][1:5]), int(call["id"][5:])
            numbers[call["id"]] = f"call_{step}_{index}"
            arguments = json.loads(call["function"]["arguments"])
            name = canonical_name(call["function"]["name"])
            calls.append(ToolCall(id=numbers[call["id"]], name=name, arguments=arguments))
        extra = {}
        if row["role"] == "tool":
            extra = {
                "tool_call_id": numbers[row["tool_call_id"]],
                "name": canonical_name(row["name"]),
            }
        content = row["content"] or None
        messages.append(Message(role=row["role"], content=content, tool_calls=calls, **extra))
    tools = []
    for tool in body.get("tools") or ():
        function = tool["function"]
        name = canonical_name(function["name"])
        facts = {"description": function["description"], "parameters": function["parameters"]}
        tools.append(ToolSpec(name=name, **facts, domain=name.split(".")[0], mutates=False))
    return messages, tools


class Server:
    """`kind` decides which interface it offers. The other switches are faults to be found."""

    def __init__(self, kind, hint=False, drop_tools=False, deaf=(), hides=()):
        self.kind, self.hint, self.drop_tools = kind, hint, drop_tools
        self.deaf, self.hides, self.family = set(deaf), set(hides), None

    def text(self, body):
        messages, tools = canonical(body)
        if self.hint and tools and body.get("tool_choice") == "none":
            last = max(i for i, m in enumerate(messages) if m.role == "user")
            changed = messages[last].model_copy(update={"content": messages[last].content + HINT})
            messages[last] = changed
        return inference_prompt(self.family, messages, [] if self.drop_tools else tools)

    def ids(self, text):
        return self.family.tokenizer.encode(text, add_special_tokens=False).ids

    def __call__(self, request):
        path, body = request.url.path, json.loads(request.content or b"{}")
        if path == "/v1/models":
            owner = "llamacpp" if self.kind == "llama-server" else "vllm"
            card = {"id": "m14-q4", "owned_by": owner, "root": "/tmp/m14-q4@abc"}
            return httpx.Response(200, json={"data": [card]})
        if path == "/props":
            return httpx.Response(200, json={"model_path": "/tmp/m14-q4@abc/m14-q4.gguf"})
        if path == "/apply-template":
            return httpx.Response(200, json={"prompt": self.text(body).removeprefix("<s>")})
        if path == "/tokenize":
            text = "<s>" + body["content"] if "content" in body else self.text(body)
            ids = self.ids(text)
            return httpx.Response(200, json={"tokens": ids, "count": len(ids)})
        forced = next(iter(body.get("logit_bias", {})), None)
        reply, reason, used = "x", "length", body["max_tokens"]
        if forced is not None:
            token = self.family.tokenizer.id_to_token(int(forced))
            stops = token in self.family.spec.terminators and token not in self.deaf
            reply = "" if stops or token in self.hides else token * used
            reason, used = ("stop", 1) if stops else ("length", used)
        choice = {"message": {"content": reply}, "finish_reason": reason}
        usage = {"prompt_tokens": len(self.ids(self.text(body))), "completion_tokens": used}
        return httpx.Response(200, json={"choices": [choice], "usage": usage})


def _check(family, server, model="m14-q4"):
    server.family, document = family, canonical_document(family)

    async def ask():
        transport = httpx.MockTransport(server)
        async with ChatEndpoint("http://x/v1", model, transport=transport) as endpoint:
            return await servercheck.check(endpoint, document)

    return asyncio.run(ask())


@pytest.mark.parametrize("kind", ["vllm", "llama-server"])
def test_a_good_server_has_no_problems(check, kind):
    report = check(Server(kind))
    assert report["problems"] == []
    assert (report["server"], report["prompts"]) == (kind, 10)
    assert "m14-q4@abc" in report["weights"]


def test_the_hint_that_forbids_tools_is_found(check):
    report = check(Server("llama-server", hint=True))
    assert len(report["problems"]) == 9, "every case that declares tools"
    found = report["problems"][0]
    assert found["token"] is not None and "Tool calling" in found["text"][1]
    assert "Tool calling" not in found["text"][0]


@pytest.mark.parametrize("kind", ["vllm", "llama-server"])
def test_missing_tool_declarations_are_found(check, kind):
    problems = check(Server(kind, drop_tools=True))["problems"]
    assert {p["case"] for p in problems} >= {"single", "parallel", "nested", "long"}
    assert all(p["used"] < p["expected"] for p in problems)


def test_a_changed_end_token_is_found(check):
    problems = check(Server("vllm", deaf=["</s>"]))["problems"]
    assert problems == [{"stop": "</s>", "finish_reason": "length", "used": 4}]


def test_hidden_markers_are_found(check):
    problems = check(Server("llama-server", hides=["[TOOL_CALLS]"]))["problems"]
    assert problems == [{"marker": "[TOOL_CALLS]", "content": ""}]


def test_another_model_is_refused_before_anything_is_asked(check):
    with pytest.raises(EndpointError, match="does not serve e4-q4"):
        check(Server("vllm"), model="e4-q4")


def test_the_first_difference():
    assert servercheck.first_difference([1, 2, 3], [1, 2, 3]) is None
    assert servercheck.first_difference([1, 2, 3], [1, 9, 3]) == 1
    assert servercheck.first_difference([1, 2], [1, 2, 3]) == 2


# The committed prompts


@pytest.mark.parametrize("name", ["gemma-4-31b", "gemma-4-e4b", NAME])
def test_the_canonical_prompts_are_current(name):
    path = ROOT / f"configs/export/prompts/{name}.json"
    saved = servercheck.load(path)
    spec = load_specs(ROOT / "configs/train/families.yaml")[name]
    assert saved["tokenizer"] == TextFamily(spec, ROOT).digests
    assert set(saved["stops"]) == set(spec.terminators)
    ids = [case["id"] for case in saved["cases"]]
    assert ids == [
        *("direct", "no-system-prompt", "no-tools", "clarify", "single", "parallel"),
        *("nested", "recovery", "unicode", "long"),
    ]
    found = real_family(name)
    if found is not None:
        assert dump(canonical_document(found)) == path.read_text("utf-8")


@pytest.mark.parametrize("name", ["gemma-4-31b", "gemma-4-e4b", NAME])
def test_canonical_prompts_begin_once_and_end_before_the_reply(name):
    saved = servercheck.load(ROOT / f"configs/export/prompts/{name}.json")
    spec = load_specs(ROOT / "configs/train/families.yaml")[name]
    endings = {"gemma4": r"(<\|turn>model\n(<\|channel>thought\n<channel\|>)?|<tool_response\|>)$"}
    pattern = endings.get(saved["parser"], r"(\[/INST\]|\[/TOOL_RESULTS\])$")
    for case in saved["cases"]:
        assert case["text"].count(spec.bos) == 1 and case["text"].startswith(spec.bos)
        assert re.search(pattern, case["text"]), case["id"]


def test_no_canonical_prompt_is_evaluation_text():
    from publish import evaluation_hits

    hits = evaluation_hits(ROOT)
    for case in servercheck.load(ROOT / f"configs/export/prompts/{NAME}.json")["cases"]:
        for message in case["messages"]:
            assert hits(message.get("content") or "") == []
