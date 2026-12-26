"""Hand-written rows in each source's own format: one that is kept and one that is refused."""

import copy
import json
from pathlib import Path

import jinja2
import pytest

pytest.importorskip("datasketch", reason="needs the engine group")

from enginekit import evaluation
from temper_engine.importers import toucan, when2call, xlam
from temper_engine.importers.base import (
    Rejection,
    Report,
    argument_problem,
    behavior_of,
    collect,
    deduplicate,
    parameter,
    python_type,
    resembles_heldout,
    sample,
    screen,
    tool_name,
)
from temper_engine.wire import canonical_name, wire_messages, wire_name, wire_tools
from temper_sandbox.core.records import Message

FIXTURES = Path(__file__).parent / "fixtures"
THIRTEEN = "Move the blue crate beside the north gate before nine and tell Priya"


def load(name):
    return [json.loads(line) for line in (FIXTURES / f"{name}.jsonl").open(encoding="utf-8")]


SOURCES = {
    "when2call_train_sft": (when2call.convert_sft, True, ["prompt_is_not_one_user_message"]),
    "when2call_train_pref": (
        when2call.convert_preference,
        True,
        ["branches_have_different_prompts"],
    ),
    "xlam": (xlam.convert, False, ["undeclared_tool"]),
    "toucan": (toucan.convert, False, ["prohibited_generator", "unmatched_result"]),
}


def rows_of(name):
    rows = load(name)
    return list(enumerate(rows)) if SOURCES[name][1] else rows


@pytest.mark.parametrize("name", SOURCES)
def test_every_format_keeps_good_rows_and_names_the_reason_for_the_rest(name):
    convert, _, expected = SOURCES[name]
    report = Report(name)
    found = collect(rows_of(name), convert, evaluation(), report)
    assert len(found) == report.raw - len(expected) >= 1
    assert sorted(reason.split(":")[1] for reason in report.reasons) == sorted(expected)
    sample(found, 100, 1, report)
    assert sum(report.stages().values()) == report.raw
    for example in found:
        assert example.verification_scope == "structural"
        assert example.verdict is None
        assert example.license and example.lineage.generators and example.lineage.row_sha256
        assert example.lineage.revision and example.lineage.split == "train"


def kept(name, position=0):
    return SOURCES[name][0](rows_of(name)[position])


# When2Call


def test_when2call_types_become_json_schema():
    example = kept("when2call_train_sft")
    (tool,) = example.tools
    assert tool.name == "get_weather_now"
    assert tool.parameters == {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "City.", "default": "Oslo"},
            "days": {"type": "integer", "description": "Days.", "default": 3},
            "bounds": {
                "type": "array",
                "description": "Box.",
                "items": {"type": "array", "items": {"type": "number"}},
            },
        },
        "required": ["city"],
    }
    assert example.behavior == "clarify"


def test_when2call_calls_leave_their_markup():
    example = kept("when2call_train_pref")
    (reply,) = example.chosen
    assert reply.content is None
    (call,) = reply.tool_calls
    assert (call.id, call.name) == ("call_1_0", "get_weather_now")
    assert call.arguments == {"city": "Oslo", "days": 2}
    assert (example.chosen_behavior, example.rejected_behavior) == ("call", "refuse")
    assert example.branches[0][:1] == example.branches[1][:1] == example.prompt


def damaged_pair(**changes):
    return 0, {**load("when2call_train_pref")[0], **changes}


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"chosen_response": {"role": "user", "content": "x"}}, "not_from_the_assistant"),
        ({"chosen_response": {"role": "assistant", "content": " "}}, "empty_reply"),
        (
            {"chosen_response": {"role": "assistant", "content": "<TOOLCALL>[{]</TOOLCALL>"}},
            "malformed_call",
        ),
        (
            {"rejected_response": load("when2call_train_pref")[0]["chosen_response"]},
            "identical_branches",
        ),
        ({"tools": ["{"]}, "malformed_tool"),
        ({"extra": 1}, "unexpected_fields"),
    ],
)
def test_damaged_preferences_are_refused(changes, reason):
    with pytest.raises(Rejection, match=reason):
        when2call.convert_preference(damaged_pair(**changes))


def test_only_the_rejected_reply_may_call_wrongly():
    wrong = '<TOOLCALL>[{"name": "launch_rocket", "arguments": {}}]</TOOLCALL>'
    reply = {"role": "assistant", "content": wrong}
    example = when2call.convert_preference(damaged_pair(rejected_response=reply))
    assert example.lineage.notes == {"rejected_call": "undeclared_tool"}
    with pytest.raises(Rejection, match="undeclared_tool"):
        when2call.convert_preference(damaged_pair(chosen_response=reply))


# xLAM


def test_xlam_keeps_nested_arguments_and_credits_the_source():
    example = kept("xlam")
    (call,) = example.messages[1].tool_calls
    assert (call.name, call.arguments) == ("math_product", {"values": [2, 3.5, 4]})
    parameters = example.tools[0].parameters
    assert parameters["required"] == ["values"]
    assert parameters["properties"]["values"]["items"] == {"type": "number"}
    assert example.lineage.generators == ["deepseek-ai/DeepSeek-V2-Chat"]
    assert "APIGen" in example.lineage.credit and "research" in example.lineage.credit


# Toucan


def test_toucan_joins_turns_and_links_parallel_results():
    example = kept("toucan")
    assert [m.role for m in example.messages] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    first = example.messages[1]
    assert first.content == "I look up both places."
    assert [call.arguments["query"] for call in first.tool_calls] == ["Louvre", "Sacré-Cœur"]
    assert [m.tool_call_id for m in example.messages[2:4]] == ["call_1_0", "call_1_1"]
    assert "$schema" not in example.tools[0].parameters


def test_toucan_hermes_tools_leave_other_instructions_in_place():
    example = kept("toucan", 2)
    assert example.messages[0] == Message(role="system", content="Answer in French.")
    assert [tool.name for tool in example.tools] == ["maps_find_place", "maps_route"]
    assert example.messages[2].thinking == "I should search."
    assert example.lineage.notes["user_turns"] == "2"
    assert example.lineage.notes["subset"] == "multi-turn"


def changed_toucan(edit, position=0):
    row = copy.deepcopy(load("toucan")[position])
    messages = json.loads(row["messages"])
    edit(row, messages)
    if "messages" in row and row["messages"] is not None:
        row["messages"] = json.dumps(messages)
    return row


def steps(*models):
    entries = [{"generation_params": {"step": s, "model_path": m}} for s, m in models]
    return json.dumps({"synthetic_data_gen_configs": entries})


KIMI, OSS = "RedHatAI/Kimi-K2-Instruct-quantized.w4a16", "openai/gpt-oss-120b"


@pytest.mark.parametrize(
    ("edit", "stage", "reason"),
    [
        (lambda r, m: r.update(config="Qwen3"), "provenance", "configuration_not_allowed"),
        (lambda r, m: r.update(config="SFT"), "provenance", "configuration_not_allowed"),
        (lambda r, m: r.update(metadata="{}"), "provenance", "unidentified_generator"),
        (
            lambda r, m: r.update(metadata=steps(("1.2", ""), ("4.1", KIMI))),
            "provenance",
            "unidentified_generator",
        ),
        (
            # The step repeats, and only the first entry is prohibited.
            lambda r, m: r.update(metadata=steps(("4.1", "Qwen/Qwen3-32B"), ("4.1", KIMI))),
            "provenance",
            "prohibited_generator",
        ),
        (
            lambda r, m: r.update(metadata=steps(("4.1", "someone/else"))),
            "provenance",
            "unexpected_generator",
        ),
        (lambda r, m: r.update(response_quality_assessment=""), "structural", "not_rated"),
        (
            lambda r, m: r.update(
                response_quality_assessment='{"completeness":{"score":4},"overall_score":4.5}'
            ),
            "structural",
            "below_the_quality_tier",
        ),
        (lambda r, m: m[0].update(content="No tools."), "structural", "no_tool_declarations"),
        (
            lambda r, m: m[0].update(content=m[0]["content"].replace("[{", "[{,", 1)),
            "structural",
            "malformed_tool",
        ),
        (lambda r, m: m[3]["function_call"].update(name="x"), "structural", "undeclared_tool"),
        (
            lambda r, m: m[3]["function_call"].update(arguments='{"q": "Louvre"}'),
            "structural",
            "unknown_argument",
        ),
        (
            lambda r, m: m[3]["function_call"].update(arguments='{"query": 3}'),
            "structural",
            "wrong_argument_type",
        ),
        (lambda r, m: m.pop(6), "structural", "unmatched_result"),
        (lambda r, m: m.pop(), "structural", "no_final_answer"),
        (lambda r, m: m[1].update(content="x" * 30_000), "structural", "too_long"),
    ],
)
def test_toucan_refusals(edit, stage, reason):
    with pytest.raises(Rejection) as caught:
        toucan.convert(changed_toucan(edit))
    assert (caught.value.stage, caught.value.reason) == (stage, reason)


def test_a_kimi_file_finished_by_the_other_allowed_model_is_fine():
    row = changed_toucan(lambda r, m: r.update(metadata=steps(("4.1", KIMI), ("4.2", OSS))))
    assert toucan.convert(row).lineage.generators == sorted([KIMI, OSS])


# Shared rules


@pytest.mark.parametrize(
    ("text", "schema"),
    [
        ("str", {"type": "string"}),
        ("List", {"type": "array"}),
        ("Union[int, float]", {"type": "number"}),
        ("Union[str, int]", {"anyOf": [{"type": "string"}, {"type": "integer"}]}),
        ("Dict[str, int]", {"type": "object"}),
        ("Tuple[float, float]", {"type": "array", "items": {"type": "number"}}),
        ("Callable[[float], float]", {"type": "string"}),
        ("Optional[int]", {"type": "integer"}),
    ],
)
def test_python_types(text, schema):
    assert python_type(text) == schema


def test_an_unknown_type_is_refused():
    with pytest.raises(Rejection, match="unknown_parameter_type"):
        python_type("np.ndarray[1]")


def test_defaults_follow_the_declared_type():
    assert parameter({"type": "int, optional", "default": "28800"})[0]["default"] == 28800
    assert "default" not in parameter({"type": "int", "default": "40.7x"})[0]
    assert parameter({"type": "str, default='fr, FR'"}) == ({"type": "string"}, True)


def test_argument_rules():
    schema = {"properties": {"n": {"type": "integer"}, "u": {"type": ["string", "null"]}}}
    assert argument_problem({"n": 1, "u": None}, schema) is None
    assert argument_problem({"n": True}, schema) == "wrong_argument_type"
    assert argument_problem({"u": 1}, schema) == "wrong_argument_type"
    assert argument_problem({}, {**schema, "required": ["n"]}) == "missing_argument"
    assert argument_problem({"x": 1}, schema) == "unknown_argument"
    assert argument_problem({"x": 1}, {**schema, "additionalProperties": True}) is None


@pytest.mark.parametrize("raw", ["get weather-now", "a__b", "math.toolkit::sum", "_x_"])
def test_names_survive_the_wire_format(raw):
    name = tool_name(raw)
    assert canonical_name(wire_name(name)) == name


def test_colliding_names_are_ambiguous():
    row = damaged_pair()
    row[1]["tools"] = [t.replace("weather-now", n) for t in row[1]["tools"] for n in ("a-b", "a_b")]
    with pytest.raises(Rejection, match="ambiguous_tool_name"):
        when2call.convert_preference(row)


@pytest.mark.parametrize("name", SOURCES)
def test_imported_rows_render_in_the_shared_wire_format(name):
    template = Path(__file__).parents[1] / "engine/templates/gemma-4-31b-it.jinja"
    environment = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    environment.globals["raise_exception"] = lambda message: pytest.fail(message)
    example = kept(name)
    for branch in example.branches:
        rows = wire_messages(branch)
        for row in rows:
            for call in row.get("tool_calls", []):
                call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        text = environment.from_string(template.read_text("utf-8")).render(
            messages=rows, tools=wire_tools(example.tools), bos_token="<bos>"
        )
        assert all(tool.name in text for tool in example.tools)


# Evaluation text and the held-out domain


def test_overlap_is_found_in_any_part_of_an_imported_row():
    index = evaluation(THIRTEEN)
    row = changed_toucan(lambda r, m: m[5].update(content=f"Note: {THIRTEEN}."))
    pair = damaged_pair(rejected_response={"role": "assistant", "content": THIRTEEN})
    for example in (toucan.convert(row), when2call.convert_preference(pair)):
        with pytest.raises(Rejection, match="overlap: window:test"):
            screen(example, index)
        screen(example, evaluation())


@pytest.mark.parametrize(
    "text",
    ["Review PR #12", "Merge the pull request", "Do a code review of a.py", "pull-request 4"],
)
def test_pull_request_work_stays_out(text):
    row = changed_toucan(lambda r, m: m[1].update(content=text))
    assert resembles_heldout(toucan.convert(row))


def test_ordinary_requests_are_not_mistaken_for_review():
    assert not resembles_heldout(kept("toucan"))
    row = changed_toucan(lambda r, m: m[1].update(content="Request a review of my Paris hotel."))
    assert not resembles_heldout(toucan.convert(row))


# Accounting


def many(count):
    row = load("when2call_train_sft")[0]
    rows = []
    for number in range(count):
        made = copy.deepcopy(row)
        made["messages"][0]["content"] = f"Umbrella number {number} in town {number * 7}?"
        rows.append(made)
    return rows


def test_every_raw_row_is_counted_once():
    rows = many(12)
    rows += [copy.deepcopy(rows[0]), {"tools": [], "messages": []}]
    rows[3]["messages"][0]["content"] = THIRTEEN
    report = Report("pool")
    found = collect(enumerate(rows), when2call.convert_sft, evaluation(THIRTEEN), report)
    selected = sample(deduplicate(found, report, 1), 5, 1, report)
    assert len(selected) == 5
    (repeat,) = report.repeats
    assert (repeat["removed"], repeat["winner"]) == (
        "when2call/train_sft/00012",
        "when2call/train_sft/00000",
    )
    assert (repeat["method"], repeat["similarity"]) == ("exact_text", 1.0)
    assert report.stages() == {
        "structural": 1,
        "provenance": 0,
        "overlap": 1,
        "duplicate": 1,
        "surplus": 6,
        "selected": 5,
    }
    report.raw += 1
    with pytest.raises(RuntimeError, match="does not add up"):
        report.check()


def test_a_larger_sample_starts_with_the_smaller_one():
    def draw(cap):
        report = Report("pool")
        found = collect(enumerate(many(12)), when2call.convert_sft, evaluation(), report)
        return [example.example_id for example in sample(found, cap, 1, report)]

    assert draw(9)[:4] == draw(4)
    assert draw(50) != sorted(draw(50))


@pytest.mark.parametrize(
    ("text", "behavior"),
    [
        ("Which city are you in?", "clarify"),
        ("To proceed, I'll need the image URL.", "clarify"),
        ("Please provide the page number.", "clarify"),
        ("We can't use a negative count. Could you give a valid one?", "clarify"),
        ("Apologies, but I'm unable to look that up.", "refuse"),
        ("I\u2019m sorry, I can\u2019t do that. A travel agent may help.", "refuse"),
        ("The capital is Oslo.", "direct"),
        ("The tower opened in 1889. I don't have today's visitor count.", "direct"),
    ],
)
def test_replies_are_classified_by_what_they_do(text, behavior):
    assert behavior_of(Message(role="assistant", content=text)) == behavior
