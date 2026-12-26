import pytest
from temper_train.trace import TraceError, compare


def rows(first, last, **changes):
    return [
        {
            "update": u,
            "loss": 1 / u,
            "lr": 0.1,
            "input_ids": [f"row-{u}"],
            **changes.get(f"u{u}", {}),
        }
        for u in range(first, last + 1)
    ]


def test_reports_worst_step_and_first_divergence():
    changes = {"u33": {"loss": 1 / 33 + 2e-4}, "u40": {"loss": 1 / 40 - 3e-4}}
    result = compare(rows(1, 50), rows(31, 50, **changes), first=31, last=50)
    assert not result.passed
    assert (result.first_divergence, result.worst_step) == (33, 40)
    assert result.max_error == pytest.approx(3e-4)
    assert len(result.errors) == 20


def test_matching_losses_do_not_hide_different_inputs_or_rates():
    swapped = rows(31, 50, u35={"input_ids": ["row-99"]}, u36={"lr": 0.2})
    result = compare(rows(1, 50), swapped, first=31, last=50)
    assert result.max_error == 0
    assert (result.first_input_mismatch, result.first_lr_mismatch) == (35, 36)
    assert not result.passed


@pytest.mark.parametrize(
    "candidate",
    [rows(32, 50), rows(30, 50), rows(31, 50) + rows(50, 50)],
    ids=["skipped", "extra", "repeated"],
)
def test_missing_or_repeated_updates_fail(candidate):
    with pytest.raises(TraceError):
        compare(rows(1, 50), candidate, first=31, last=50)
