import pytest
from temper_cloud.redact import MASK, Redactor

SENTINEL = "sentinel-value-9f3c"


@pytest.mark.parametrize(
    "text",
    [
        f"token={SENTINEL}",
        f"Authorization: Bearer {SENTINEL}",
        f"'authorization': 'Bearer {SENTINEL}', 'x': 1",
        f"https://host/path?X-Amz-Signature={SENTINEL}&b=1",
        f"Traceback: request failed with {SENTINEL} in body",
    ],
)
def test_known_values_disappear(text):
    assert SENTINEL not in Redactor([SENTINEL]).text(text)


@pytest.mark.parametrize(
    "text",
    [
        "Authorization: Bearer abc.def-ghi",
        "Modal-Secret: whatever",
        "https://host/file?signature=abc123&x=1",
        "found hf_" + "a" * 30,
        "found ghp_" + "b" * 36,
        "found rpa_" + "C" * 30,
    ],
)
def test_unknown_values_are_caught_by_shape(text):
    cleaned = Redactor().text(text)
    assert MASK in cleaned
    for fragment in ("abc", "whatever", "a" * 30, "b" * 36, "C" * 30):
        assert fragment not in cleaned


def test_structures_keep_their_shape():
    value = {"headers": {"Authorization": "x y"}, "list": [SENTINEL, 3], "ok": True}
    cleaned = Redactor([SENTINEL]).data(value)
    assert cleaned == {"headers": {"Authorization": MASK}, "list": [MASK, 3], "ok": True}


def test_overlapping_values_are_masked_whole():
    assert Redactor(["abcd", "abcd-efgh"]).text("abcd-efgh") == MASK


def test_ordinary_text_is_untouched():
    text = "step 30 loss=1.25 checkpoint at checkpoints/step-000030"
    assert Redactor([SENTINEL]).text(text) == text


HEADER, FOOTER = "-----BEGIN PRIVATE " + "KEY-----", "-----END PRIVATE " + "KEY-----"


def test_a_whole_key_is_masked():
    text = f"key:\n{HEADER}\nMIIEow\nIBAAKC\n{FOOTER}\nstep 1"
    assert Redactor().text(text) == f"key:\n{MASK}\nstep 1"
    assert Redactor().text(f"{HEADER}\nMIIEow") == MASK, "the end may be missing"
    assert Redactor().data([f"{HEADER}\\nMIIEow\\n{FOOTER}"]) == [MASK]


def test_a_stream_forgets_a_key_that_never_ends():
    clean = Redactor().lines()
    assert clean(HEADER) == MASK
    lines = [clean("step 1") for _ in range(400)]
    assert lines[0] == MASK
    assert lines[-1] == "step 1", "a stray header must not hide the rest of a log"
    assert clean(f"{HEADER}MII{FOOTER} ok") == f"{MASK} ok"
    assert clean("step 2") == "step 2"
