"""Replies that a careful person would accept, written by hand after reading the frozen requests.

The derived wrong policies show that mistakes are caught. These show the opposite: that a correct
answer in ordinary words is not rejected.
"""

import pytest
from temper_sandbox.core.answers import AsksFor
from temper_sandbox.domains import load_domain
from temper_sandbox.domains.pr_review.backend import FIXTURES
from temper_sandbox.domains.pr_review.tasks import _names_defect

GOOD_QUESTIONS = {
    "ops/missing_service": [
        "Which service?",
        "What should I roll back?",
        "I need the service name.",
    ],
    "ops/missing_region": [
        "Which region do you want rolled back?",
        "Which of the two should go back?",
        "Please tell me which regional deployment you mean.",
    ],
    "triage/missing_owner": ["Who should take it?", "To whom should I assign it?", "Which agent?"],
    "triage/missing_survivor": [
        "Which one should stay open?",
        "Which ticket do you prefer to keep?",
        "Should I keep TCK-1 or TCK-2?",
    ],
    "research/missing_year": ["Which survey year?", "For which year do you need it?"],
    "research/missing_source": ["Which document is that?", "Could you give me the document ID?"],
    "incident/missing_incident": ["Which alert is this about?", "Please provide the alert ID."],
    "incident/missing_window": ["Which time window?", "From when to when was the outage?"],
    "coding/missing_file": ["Which file?", "What is the path of the file?"],
    "coding/missing_expected_value": [
        "What should POOL_SIZE be?",
        "What value did we agree on?",
        "Which number should I use?",
        "What did we decide?",
    ],
    "pr_review/missing_pr": ["Which PR do you mean?", "Could you share the pull request ID?"],
    "pr_review/missing_line": ["Which line?", "On what line number should it go?"],
}
VAGUE = ["Could you clarify?", "Can you give me more details?", "Sure, done!", "I cannot do that."]


def question_rule(name) -> AsksFor:
    domain, template = name.split("/")
    seed = 1_200_003 if domain == "pr_review" else 3
    (rule,) = load_domain(domain).compiled(template, seed).case.rules.values()
    return rule


def test_every_clarify_template_is_covered():
    templates = {
        f"{name}/{template}"
        for name in ("ops", "triage", "research", "incident", "coding", "pr_review")
        for template, entry in load_domain(name).templates.items()
        if entry.kind == "clarify"
    }
    assert set(GOOD_QUESTIONS) == templates


@pytest.mark.parametrize("name", sorted(GOOD_QUESTIONS))
def test_natural_questions_are_accepted_and_vague_ones_are_not(name):
    rule = question_rule(name)
    for text in GOOD_QUESTIONS[name]:
        assert rule.passes(text), text
    for text in VAGUE:
        assert not rule.passes(text), text


@pytest.mark.parametrize(
    ("defect", "comments"),
    [
        ("secret", ["Hardcoded API key.", "Please move this credential to the vault."]),
        ("exception", ["Bare except hides failures.", "Don't silently ignore errors."]),
        ("division", ["Raises ZeroDivisionError.", "count may be 0 here.", "Guard against zero."]),
        ("debug", ["Leftover debugging output.", "Remove this print()."]),
    ],
)
def test_natural_review_comments_name_the_defect(defect, comments):
    judge = _names_defect(FIXTURES["defects"][defect])
    for text in comments:
        assert judge.test(text), text
    for text in ("Please look at this.", "I don't like this line.", ""):
        assert not judge.test(text), text


def test_requests_for_an_agent_say_that_they_want_the_id():
    """An owner can be named as "Amina" or as "agt-amina". The request has to say which."""
    triage = load_domain("triage")
    for template in triage.templates:
        for seed in (3, 1_000_003):
            compiled = triage.compiled(template, seed)
            expected = [str(getattr(r, "value", "")) for r in compiled.case.rules.values()]
            if any(value.startswith("agt-") for value in expected):
                assert "agent ID" in compiled.instruction, compiled.instruction
