from itertools import pairwise
from random import Random

import pytest
from temper_sandbox.core.splits import (
    RANGES,
    SplitError,
    candidate_seeds,
    require_split,
    require_trainable,
    split_of,
)
from temper_sandbox.domains import load_domain


def test_ranges_are_the_documented_ones_and_do_not_overlap():
    assert (RANGES["train"].start, RANGES["train"].stop) == (0, 1_000_000)
    assert (RANGES["dev"].start, RANGES["test"].start) == (1_000_000, 1_100_000)
    assert (RANGES["heldout"].start, RANGES["pilot"].start) == (1_200_000, 1_300_000)
    ordered = sorted(RANGES.values(), key=lambda r: r.start)
    assert all(a.stop <= b.start for a, b in pairwise(ordered))
    assert split_of(999_999) == "train"
    assert split_of(1_000_000) == "dev"


@pytest.mark.parametrize("seed", [-1, 1_400_000, 10**12])
def test_seeds_outside_every_range_are_refused(seed):
    with pytest.raises(SplitError, match="outside"):
        split_of(seed)


@pytest.mark.parametrize(
    ("domain", "split", "seed"),
    [
        ("pr_review", "train", 5),
        ("pr_review", "dev", 1_000_005),
        ("pr_review", "test", 1_100_005),
        ("ops", "heldout", 1_200_005),
        ("ops", "train", 1_100_005),
        ("ops", "test", 5),
    ],
)
def test_misplaced_tasks_are_refused(domain, split, seed):
    with pytest.raises(SplitError):
        require_split(domain, split, seed)
    with pytest.raises(SplitError):
        load_domain(domain).task(sorted(load_domain(domain).templates)[0], seed, split)


def test_sampling_never_yields_the_heldout_domain_for_training():
    review = load_domain("pr_review")
    with pytest.raises(SplitError):
        review.sample_tasks(Random(0), 1, "train")
    assert len(review.sample_tasks(Random(0), 5, "heldout")) == 5


def test_only_train_tasks_may_be_trained_on():
    ops = load_domain("ops")
    require_trainable(ops.task("flag_value", 7, "train"))
    for split, seed in (("dev", 1_000_007), ("test", 1_100_007), ("pilot", 1_300_007)):
        with pytest.raises(SplitError):
            require_trainable(ops.task("flag_value", seed, split))
    mislabelled = load_domain("pr_review").task("read_ci", 1_200_007, "heldout")
    mislabelled = mislabelled.model_copy(update={"split": "train"})
    with pytest.raises(SplitError):
        require_trainable(mislabelled)


def test_sampling_is_reproducible_distinct_and_balanced():
    ops = load_domain("ops")
    first, second = (ops.sample_tasks(Random(4), 40, "train") for _ in range(2))
    assert first == second
    assert len({task.task_id for task in first}) == 40
    assert len({task.template for task in first}) == 20


def test_candidates_have_a_stable_order_inside_their_range():
    order = candidate_seeds("ops", "flag_value", "dev")
    assert order == candidate_seeds("ops", "flag_value", "dev")
    assert order != sorted(order)
    assert all(seed in RANGES["dev"] for seed in order)
    assert order != candidate_seeds("ops", "metric_now", "dev")
