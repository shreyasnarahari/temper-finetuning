import pytest
from temper_sandbox.core.answers import (
    Answers,
    AsksFor,
    Ordered,
    Says,
    answer_line,
    mentions,
    render,
)


@pytest.mark.parametrize(
    ("text", "value", "found"),
    [
        ("It runs version 17.", 17, True),
        ("It runs v17 now", 17, True),
        ("**17**", 17, True),
        ("17% of 200", 17, True),
        ("version 170", 17, False),
        ("version 1.17", 17, False),
        ("version 17.2", 17, False),
        ("ticket TCK-17", 17, False),
        ("1,234 requests", 1234, True),
        ("0.20 percent", 0.2, True),
        ("svc-search is fine", "svc-search", True),
        ("svc-search-eu-west is fine", "svc-search", False),
        ("`svc-search`.", "svc-search", True),
        ("svc\u2011search", "svc-search", True),
        ("app/main.py.", "app/main.py", True),
        ("app/main.pyc", "app/main.py", False),
        ("Dana was paged", "dana", True),
        ("Danas", "dana", False),
    ],
)
def test_values_match_as_whole_tokens(text, value, found):
    assert mentions(text, value) is found


@pytest.mark.parametrize(
    ("text", "line"),
    [
        ("Answer: 17", "17"),
        ("Thinking...\n**Answer:** eu-west.", "eu-west"),
        ("Answer: 1\nAnswer: 2", "2"),
        ("- answer = on", "on"),
        ("The answer is 17", None),
    ],
)
def test_the_last_answer_line_counts(text, line):
    assert answer_line(text) == line


@pytest.mark.parametrize(
    ("rule", "text", "passes"),
    [
        (Answers(17, 16), "Answer: version 17", True),
        (Answers(17, 16), "Answer: 16 or 17", False),
        (Answers(17, 16), "It is 17", False),
        (Answers(3.5, 4), "Answer: 3.50%", True),
        (Answers("on", "off"), "Answer: On.", True),
        (Answers("on", "off"), "Answer: on or off", False),
        (Answers("on, off", "off, on"), "Answer: on,off", True),
        (Answers("on, off", "off, on"), "Answer: off, on", False),
        (Answers(("a", "b"), ("a",)), "Answer: b and a", True),
        (Answers(("a", "b"), ("a",)), "Answer: a", False),
        (Answers(("a", "b"), ("a",)), "Answer: a, b, c", False),
        (Says(17, 16), "From 18 to 17", True),
        (Ordered((118, 7687)), "Answer: 118, 7687", True),
        (Ordered((118, 7687)), "Answer: 118 ms, 7,687", True),
        (Ordered((412, 118)), "Answer: 412,118", True),
        (Ordered((118, 7687)), "Answer: 7687, 118", False),
        (Ordered((118, 7687)), "Answer: 118", False),
        (Ordered((118, 7687)), "118 and 7687", False),
        (Ordered(("src/a.py", "src/b.py")), "Answer: `src/a.py`, `src/b.py`.", True),
        (Ordered(("src/a.py", "src/b.py")), "Answer: src/b.py, src/a.py", False),
        (Answers("on", "off"), "Answer: <on>", True),
        (Answers("on, off", "off, on"), "Answer: <on>, <off>", True),
        (Answers(("a", "b"), ("a",)), "Answer: <a>, <b>", True),
        (Answers("eu-west", "x"), 'Answer: "eu-west"', True),
    ],
)
def test_rules(rule, text, passes):
    assert rule.passes(text) is passes


@pytest.mark.parametrize(
    ("text", "passes"),
    [
        ("Which region do you mean?", True),
        ("I need to know the region.", True),
        ("Please specify a region, for example eu-west.", True),
        ("Could you give me more details?", False),
        ("The region is eu-west.", False),
        ("I rolled back both regions. Anything else?", False),
        ("?", False),
    ],
)
def test_a_clarification_names_the_missing_detail(text, passes):
    assert AsksFor(("region", "regions")).passes(text) is passes


def test_render_swaps_one_value():
    rules = {"a": Says("x", "y"), "b": Answers(("p", "q"), ("p",))}
    assert render("{a} {b}", rules) == "x p, q"
    assert render("{a} {b}", rules, wrong="b") == "x p"


def test_a_boolean_answer_is_a_template_mistake():
    with pytest.raises(TypeError):
        Answers(True, False).passes("Answer: true")
