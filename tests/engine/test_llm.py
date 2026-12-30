import asyncio
import json
import re

import httpx
import pytest
from temper_engine.llm import GREEDY, SAMPLED, ChatEndpoint, ChatPolicy, EndpointError
from temper_engine.wire import canonical_name, wire_call_id, wire_messages, wire_name, wire_tools
from temper_sandbox.core.episode import run_attempt
from temper_sandbox.domains import DOMAINS, load_domain


def body(text, finish="stop", tokens=(100, 10)):
    usage = {"prompt_tokens": tokens[0], "completion_tokens": tokens[1]}
    choice = {"message": {"content": text}, "finish_reason": finish}
    return httpx.Response(200, json={"choices": [choice], "usage": usage})


class Server:
    """Replies in order and keeps the requests."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def attempt(server, family="gemma4", decoding=GREEDY, **options):
    ops = load_domain("ops")
    task = ops.task("flag_value", 101, "train")
    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    async def run():
        endpoint = ChatEndpoint(
            "http://host/v1", "m", "key", transport=httpx.MockTransport(server), sleep=sleep
        )
        async with endpoint:
            return await run_attempt(
                task, ops, ChatPolicy(endpoint, family, decoding, 7), **options
            )

    return task, asyncio.run(run()), waits


def flag_turns(family):
    ops = load_domain("ops")
    compiled = ops.compiled("flag_value", 101)
    key = compiled.golden[0][0].args["key"]
    calls = {
        "gemma4": f'<|tool_call>call:ops__get_flag{{key:<|"|>{key}<|"|>}}<tool_call|>',
        "ministral3": f'[TOOL_CALLS]ops__get_flag[ARGS]{{"key": "{key}"}}',
    }
    return calls[family], compiled.golden[1]


@pytest.mark.parametrize("family", ["gemma4", "ministral3"])
def test_an_episode_through_the_endpoint(family):
    call, answer = flag_turns(family)
    server = Server(body(call), body(answer))
    _, envelope, _ = attempt(server, family, SAMPLED[family])
    assert envelope.trajectory.verdict.success
    assert envelope.raw_turns == [call, answer]
    assert (envelope.trajectory.tokens_in, envelope.trajectory.tokens_out) == (200, 20)
    first, second = (json.loads(request.content) for request in server.requests)
    assert server.requests[0].url == "http://host/v1/chat/completions"
    assert server.requests[0].headers["authorization"] == "Bearer key"
    assert (first["tool_choice"], first["skip_special_tokens"], first["seed"]) == ("none", False, 7)
    assert [m["role"] for m in second["messages"]] == ["system", "user", "assistant", "tool"]
    assert second["messages"][3]["tool_call_id"] == second["messages"][2]["tool_calls"][0]["id"]
    if family == "gemma4":
        assert (first["temperature"], first["top_p"], first["top_k"]) == (1.0, 0.95, 64)
        assert first["chat_template_kwargs"] == {"enable_thinking": False}
    else:
        assert first["temperature"] == 0.1
        assert "top_k" not in first


def test_transient_failures_repeat_the_same_request():
    call, answer = flag_turns("gemma4")
    server = Server(httpx.ReadTimeout("slow"), httpx.Response(503), body(call), body(answer))
    _, envelope, waits = attempt(server)
    assert envelope.trajectory.verdict.success
    assert waits == [2.0, 4.0]
    assert len({request.content for request in server.requests[:3]}) == 1


def test_a_dead_endpoint_leaves_the_attempt_unscored():
    _, envelope, _ = attempt(Server(*[httpx.ConnectError("refused")] * 4))
    assert (envelope.status, envelope.trajectory) == ("incomplete", None)
    assert "ConnectError after 4 attempts" in envelope.failure


@pytest.mark.parametrize("status", [400, 401, 404])
def test_a_refusal_stops_the_run(status):
    with pytest.raises(EndpointError, match=str(status)):
        attempt(Server(httpx.Response(status, text="no")))


def test_malformed_and_truncated_replies_are_scored_failures():
    for reply in (body("<|tool_call>call:ops__get_flag{"), body("The flag is", finish="length")):
        _, envelope, _ = attempt(Server(reply))
        assert envelope.termination == "malformed_reply"
        assert not envelope.trajectory.verdict.success


def test_the_endpoint_is_configured_by_the_environment():
    values = {"TEMPER_LLM_BASE_URL": "http://h/v1", "TEMPER_LLM_MODEL": "m", "VLLM_API_KEY": "k"}
    endpoint = ChatEndpoint.from_environment(values)
    assert (endpoint.base_url, endpoint.model, endpoint.api_key) == ("http://h/v1", "m", "k")
    with pytest.raises(EndpointError, match="TEMPER_LLM_MODEL is not set"):
        ChatEndpoint.from_environment({"TEMPER_LLM_BASE_URL": "x"})


# The rules that mistral-common enforces on every request


@pytest.mark.parametrize("name", DOMAINS)
def test_every_tool_name_is_accepted_and_reversible(name):
    for spec, wired in zip(
        load_domain(name).tools(), wire_tools(load_domain(name).tools()), strict=True
    ):
        assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", wired["function"]["name"])
        assert canonical_name(wire_name(spec.name)) == spec.name


def test_call_ids_are_nine_alphanumeric_characters():
    seen = {wire_call_id(f"call_{step}_{index}") for step in range(1, 13) for index in range(12)}
    assert len(seen) == 144
    assert all(re.fullmatch(r"[a-zA-Z0-9]{9}", identifier) for identifier in seen)
    with pytest.raises(ValueError, match="canonical"):
        wire_call_id("x")


def test_thinking_is_not_sent_back():
    from temper_sandbox.core.records import Message

    message = Message(role="assistant", content="hi", thinking="private")
    assert "private" not in json.dumps(wire_messages([message]))


# Streaming, budgets and logs, which the data engine switches on


def stream(*pieces, finish="stop", usage=(100, 10), done=True):
    events = [{"id": "r1", "choices": [{"delta": {"content": piece}}]} for piece in pieces]
    if finish:
        events.append({"id": "r1", "choices": [{"delta": {}, "finish_reason": finish}]})
    if usage:
        counts = {"prompt_tokens": usage[0], "completion_tokens": usage[1]}
        events.append({"id": "r1", "choices": [], "usage": counts})
    lines = [f"data: {json.dumps(event)}\n\n" for event in events]
    return httpx.Response(200, text="".join(lines) + ("data: [DONE]\n\n" if done else ""))


def endpoint(server, **options):
    async def sleep(seconds):
        pass

    transport = httpx.MockTransport(server)
    return ChatEndpoint("http://host/v1", "m", "key", transport=transport, sleep=sleep, **options)


def streamed(server, **options):
    ops, logs = load_domain("ops"), []

    async def run():
        async with endpoint(server, stream=True, **options) as live:
            policy = ChatPolicy(live, "gemma4", SAMPLED["gemma4"], 7, logs.append)
            return await run_attempt(ops.task("flag_value", 101, "train"), ops, policy)

    return asyncio.run(run()), logs


def test_a_streamed_episode_equals_a_plain_one():
    call, answer = flag_turns("gemma4")
    server = Server(stream(call[:9], call[9:]), stream(*answer))
    envelope, logs = streamed(server)
    assert envelope.trajectory.verdict.success
    assert envelope.raw_turns == [call, answer]
    assert (envelope.trajectory.tokens_in, envelope.trajectory.tokens_out) == (200, 20)
    sent = json.loads(server.requests[0].content)
    assert (sent["stream"], sent["stream_options"]) == (True, {"include_usage": True})
    assert [(log.outcome, log.finish_reason, log.request_id) for log in logs] == [
        ("ok", "stop", "r1")
    ] * 2
    for log in logs:
        assert 0 <= log.first_token_seconds <= log.total_seconds
        assert log.queue_seconds >= 0


@pytest.mark.parametrize(
    "broken",
    [
        stream("The flag", finish=None, usage=None, done=False),
        httpx.Response(200, text='data: {"error": {"message": "engine died"}}\n\n'),
        httpx.Response(200, text="data: {half"),
        httpx.Response(429),
    ],
)
def test_a_cut_stream_is_sent_again_and_never_scored(broken):
    call, answer = flag_turns("gemma4")
    envelope, logs = streamed(Server(broken, stream(call), stream(answer)))
    assert envelope.trajectory.verdict.success
    assert [log.outcome == "ok" for log in logs] == [False, True, True]


def test_a_long_prompt_is_counted_and_refused():
    """Only a prompt that might not fit costs a tokenizer request."""
    call, answer = flag_turns("gemma4")
    server = Server(stream(call), stream(answer))
    assert streamed(server, context=100_000)[0].status == "scored"

    server = Server(httpx.Response(200, json={"count": 200}), stream(call))
    server.replies += [httpx.Response(200, json={"count": 977})]
    envelope, _ = streamed(server, context=2000)
    assert [request.url.path for request in server.requests] == [
        "/tokenize",
        "/v1/chat/completions",
        "/tokenize",
    ]
    counted = json.loads(server.requests[0].content)
    assert counted["chat_template_kwargs"] == {"enable_thinking": False}
    assert counted["tools"] and counted["messages"]
    assert envelope.status == "incomplete"
    assert envelope.failure == "ContextOverflowError: the prompt has 977 tokens, 976 fit"


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (httpx.Response(200, json={"data": [{"id": "other"}]}), r"serves \['other'\], not m"),
        (httpx.Response(200, json={"data": [{"id": "m", "max_model_len": 99}]}), "accepts 99"),
        (httpx.Response(401, text="no"), "401"),
    ],
)
def test_a_wrong_endpoint_is_refused_before_the_first_rollout(reply, message):
    async def run():
        async with endpoint(Server(reply), context=100) as live:
            await live.verify("m")

    with pytest.raises(EndpointError, match=message):
        asyncio.run(run())


def test_the_shared_limit_bounds_requests_in_flight():
    active, peak = 0, 0

    async def server(request):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return body("ok")

    async def run():
        async with endpoint(server, concurrency=3) as live:
            await asyncio.gather(*(live.complete({"max_tokens": 1}) for _ in range(12)))

    asyncio.run(run())
    assert peak == 3


VLLM = "This model's maximum context length is 16384 tokens. However, your request has 15900 input"
LLAMA = {"code": 400, "type": "exceed_context_size_error", "message": "the request exceeds"}


@pytest.mark.parametrize(
    "refusal",
    [{"error": {"message": VLLM, "code": 400}}, {"error": LLAMA}],
    ids=["vllm", "llama-server"],
)
def test_a_server_that_runs_out_of_context_does_not_end_the_run(refusal):
    call, _ = flag_turns("gemma4")
    server = Server(body(call), httpx.Response(400, json=refusal))
    _, envelope, waits = attempt(server)
    assert envelope.status == "incomplete"
    assert envelope.failure.startswith("ContextOverflowError")
    assert waits == [], "the same prompt will not fit the next time either"


def test_an_overflow_can_count_as_a_failed_attempt():
    call, _ = flag_turns("gemma4")
    server = Server(body(call), httpx.Response(400, json={"error": LLAMA}))
    ops = load_domain("ops")

    async def run():
        async with endpoint(server) as found:
            policy = ChatPolicy(found, "gemma4", GREEDY, overflow_is_a_reply=True)
            return await run_attempt(ops.task("flag_value", 101, "train"), ops, policy)

    envelope = asyncio.run(run())
    assert (envelope.status, envelope.termination) == ("scored", "malformed_reply")
    assert not envelope.trajectory.verdict.success
    assert envelope.parse_errors[0].startswith("no room for a reply")


def test_the_servers_limit_is_used_when_none_was_given():
    async def limit(row, **options):
        listing = httpx.Response(200, json={"data": [{"id": "m", **row}]})
        async with endpoint(Server(listing), **options) as found:
            await found.verify("m")
            return found.context

    assert asyncio.run(limit({"max_model_len": 16384})) == 16384
    assert asyncio.run(limit({"max_model_len": 16384}, context=8192)) == 8192
    assert asyncio.run(limit({})) is None
