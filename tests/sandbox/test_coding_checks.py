"""Equivalent fixes pass, near misses fail, and nothing is ever executed."""

import pytest
from temper_sandbox.domains.coding.verifier import changes_only, constants, failure

GUARD = {"kind": "guard", "function": "share", "parameter": "whole"}
DEFAULT = {"kind": "default", "function": "newest", "parameter": "limit", "expected": 20}
EDGE = {"kind": "boundary", "function": "is_adult", "parameter": "age", "expected": 18}


def share(body):
    return f'def share(part, whole):\n    """Doc."""\n{body}'


@pytest.mark.parametrize(
    "body",
    [
        "    if whole == 0:\n        return 0\n    return part / whole\n",
        "    if whole <= 0:\n        return 0.0\n    return part / whole\n",
        "    if 0 == whole: return 0\n    return part / whole\n",
        "    if not whole:\n        return 0\n    return part / whole\n",
        "    if 1 > whole:\n        return 0\n    return part / whole\n",
        "    return part / whole if whole else 0\n",
        "    return 0 if whole == 0 else part / whole\n",
        "    return part / whole if whole > 0 else 0\n",
    ],
)
def test_equivalent_guards_pass(body):
    assert failure(GUARD, share(body)) is None


@pytest.mark.parametrize(
    "body",
    [
        "    return part / whole\n",
        "    if part == 0:\n        return 0\n    return part / whole\n",
        "    if whole < 0:\n        return 0\n    return part / whole\n",
        "    if whole == 0:\n        return 1\n    return part / whole\n",
        "    if whole == 0:\n        print(0)\n    return part / whole\n",
        "    return part / whole\n    if whole == 0:\n        return 0\n",
        "    return 0 if whole else part / whole\n",
    ],
)
def test_wrong_guards_fail(body):
    assert "ZeroDivisionError" in failure(GUARD, share(body))


@pytest.mark.parametrize(
    ("expression", "passes"),
    [
        ("age >= 18", True),
        ("18 <= age", True),
        ("age > 17", True),
        ("not age < 18", True),
        ("age > 18", False),
        ("age >= 17", False),
        ("age == 18", False),
        ("size >= 18", False),
        ("True", False),
    ],
)
def test_boundaries(expression, passes):
    source = f"def is_adult(age):\n    return {expression}\n"
    assert (failure(EDGE, source) is None) is passes


@pytest.mark.parametrize(
    ("signature", "passes"),
    [
        ("rows, limit=20", True),
        ("rows, limit=50", False),
        ("rows, limit", False),
        ("rows=20", False),
    ],
)
def test_defaults(signature, passes):
    assert (failure(DEFAULT, f"def newest({signature}):\n    return rows\n") is None) is passes


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (None, "missing"),
        ("def share(", "SyntaxError"),
        ("x = 1\n", "not defined"),
        ("\0", "SyntaxError"),
        ("(" * 5000, "SyntaxError"),
    ],
)
def test_broken_sources_fail_cleanly(source, message):
    assert message in failure(GUARD, source)


def test_submitted_code_is_not_executed(tmp_path):
    marker = tmp_path / "ran"
    source = f"open({str(marker)!r}, 'w').close()\n" + share("    return part / whole\n")
    failure(GUARD, source)
    changes_only(source, source, set())
    constants(source)
    assert not marker.exists()


def test_only_named_definitions_may_change():
    original = "A = 1\nB = 2\ndef f():\n    return 1\n"
    assert changes_only(original, "A = 5\nB = 2\ndef f():\n    return 1\n", {"A"})
    assert changes_only(original, "A = 1  # note\nB = 2\n\n\ndef f():\n    return 1\n", set())
    for text in (
        "A = 1\nB = 3\ndef f():\n    return 1\n",
        "A = 1\nB = 2\n",
        original + "C = 3\n",
        7,
    ):
        assert not changes_only(original, text, {"A"})
