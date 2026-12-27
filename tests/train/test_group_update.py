"""05E: the arithmetic of one 64-completion update, and which prompts are practised."""

import random

import pytest
import torch
from stepkit import prompt_after
from temper_train.config import Curriculum, GrpoConfig
from temper_train.data.curriculum import NothingToPractiseError, Plan, admits
from temper_train.grpo import (
    Rollout,
    advantages_of,
    grpo_step_loss,
    regroup,
    review,
    summarize_update,
)
from temper_train.rewards import PARTS, StepScore
from temper_train.runs import TrainingHaltedError

GROUPS, SIZE, WIDTH, VOCABULARY = ("G0", "G1", "G2", "G3"), 16, 24, 11


def config(**changes):
    values = {
        "run": "toy-grpo",
        "family": "gemma-4-e4b",
        "base": {"repository": "toy/e4b", "revision": "a" * 40, "storage": "bf16"},
        "adapter": {"rank": 2, "alpha": 4},
        "optimizer": {"name": "adamw_torch", "learning_rate": 0.01},
        "context": 4096,
        "parent": {"run": "toy-sft"},
        "data": {"path": "p"},
    }
    return GrpoConfig.model_validate({**values, **changes})


def scored(success=False, form=0.2, arguments=0.2, extra=0.0):
    parts = dict.fromkeys(PARTS, 0.0)
    parts |= {"success": float(success), "format": form, "arguments": arguments}
    parts["extra_steps"] = extra
    names = ("call_turn", "no_call_violation", "clarify_violation")
    return StepScore(parts, {"success": success, **dict.fromkeys(names, False)}, 1, 1, ())


def fixture():
    """The four groups of the plan, with distinct lengths within each group."""
    found = []
    for slot in range(SIZE):
        cases = {
            "G0": (scored(), 3 + slot % 5, False),
            "G1": (scored(slot < 8), 6, False),
            "G2": (scored(slot == 5, 0.2, 0.0, -0.05 * (slot % 3)), 1 + slot, False),
            "G3": (scored(slot % 2 == 0), WIDTH, True),
        }
        for name, (score, length, cut) in cases.items():
            tokens = [1 + (slot + i) % (VOCABULARY - 1) for i in range(length)]
            found.append(Rollout(name, slot, tokens, "x", cut, score))
    return found


def test_the_example_totals_come_from_the_component_tests():
    totals = {name: {r.score.total for r in fixture() if r.prompt_id == name} for name in GROUPS}
    assert totals["G0"] == {0.4} and totals["G1"] == {1.4, 0.4}
    assert max(totals["G2"]) == 1.1


def test_groups_are_recovered_by_prompt_and_slot_only():
    records = fixture()
    random.Random(1).shuffle(records)
    ordered = regroup(records, GROUPS, SIZE)
    assert [(r.prompt_id, r.slot) for r in ordered] == [(g, s) for g in GROUPS for s in range(SIZE)]
    for broken, reason in (
        (records[1:], "1 completions are missing"),
        ([*records, records[0]], "1 are repeated"),
        ([*records[1:], records[1]], "1 completions are missing"),
        ([*records, Rollout("G9", 0, [1], "x", False, scored())], "1 belong to no group"),
    ):
        with pytest.raises(TrainingHaltedError, match=reason):
            regroup(broken, GROUPS, SIZE)


def test_advantages_of_the_four_groups():
    ordered = regroup(fixture(), GROUPS, SIZE)
    found = advantages_of(ordered, SIZE).view(4, SIZE)
    assert (found[0] == 0).all(), "exactly zero, not a rounding error divided by 1e-4"
    assert (found[1][:8] > 0).all() and (found[1][8:] < 0).all()
    assert found[1].sum() == pytest.approx(0, abs=1e-5)
    assert found[2].isfinite().all() and found[2].argmax() == 5 and found[2][5] < 4
    assert found.abs().max() < 4


def tensors(ordered):
    ids = torch.zeros(len(ordered), WIDTH, dtype=torch.long)
    mask = torch.zeros(len(ordered), WIDTH, dtype=torch.long)
    for i, rollout in enumerate(ordered):
        ids[i, : len(rollout.tokens)] = torch.tensor(rollout.tokens)
        mask[i, : len(rollout.tokens)] = 0 if rollout.truncated else 1
    return ids, mask


def log_probs(weights, ids):
    return torch.log_softmax(weights, -1)[torch.arange(WIDTH), ids]


@pytest.mark.parametrize("shuffled", [False, True])
def test_four_microbatches_equal_one_effective_batch(shuffled):
    """Also when the trainer mixes the groups, because the advantages were fixed before."""
    ordered = regroup(fixture(), GROUPS, SIZE)
    advantages = advantages_of(ordered, SIZE)
    ids, mask = tensors(ordered)
    tokens = int(mask.sum())
    assert tokens == sum(len(r.tokens) for r in ordered if not r.truncated)
    assert mask.view(4, -1)[3].sum() == 0, "the cut-off group counts for nothing"
    generator = torch.Generator().manual_seed(3)
    start = torch.randn(WIDTH, VOCABULARY, generator=generator, dtype=torch.float64)
    old = log_probs(start + 0.2 * torch.randn_like(start), ids)

    def gradient(parts):
        weights = start.clone().requires_grad_(True)
        total = 0.0
        for part in parts:
            loss = grpo_step_loss(
                log_probs(weights, ids[part]),
                old[part],
                advantages[part].double(),
                mask[part],
                tokens,
                config(),
            )
            loss.backward()
            total += float(loss.detach())
        return total, weights.grad

    whole = gradient([torch.arange(64)])
    order = torch.randperm(64, generator=generator) if shuffled else torch.arange(64)
    split = gradient(order.split(SIZE))
    assert split[0] == pytest.approx(whole[0], abs=1e-12)
    assert (split[1] - whole[1]).abs().max() < 1e-12
    assert whole[1].abs().max() > 1e-4

    # Averaging the microbatches, each over its own tokens, would give something else.
    wrong = 0.0
    for part in torch.arange(64).split(SIZE):
        if count := int(mask[part].sum()):
            args = (log_probs(start, ids[part]), old[part], advantages[part].double(), mask[part])
            wrong += float(grpo_step_loss(*args, count, config())) / 4
    assert abs(wrong - whole[0]) > 1e-3


def test_an_update_without_a_counted_token_gives_zero_and_not_nan():
    weights = torch.zeros(WIDTH, VOCABULARY, requires_grad=True)
    ids = torch.ones(2, WIDTH, dtype=torch.long)
    nothing = torch.zeros_like(ids)
    values = log_probs(weights, ids)
    loss = grpo_step_loss(values, values.detach(), torch.ones(2), nothing, 0, config())
    loss.backward()
    assert loss == 0 and weights.grad.abs().max() == 0


def test_the_summary_separates_equal_reward_from_equal_success():
    ordered = regroup(fixture(), GROUPS, SIZE)
    found = summarize_update(ordered, SIZE)
    assert found["groups_with_equal_reward"] == 1 and found["groups_with_equal_success"] == 1
    assert found["groups_fully_truncated"] == 1 and found["truncated"] == 0.25
    assert found["step_success"] == pytest.approx((8 + 1 + 8) / 64)
    same_success = [
        Rollout("a", i, [1], "x", False, scored(False, 0.2 * (i % 2), 0.0)) for i in range(4)
    ]
    found = summarize_update(same_success, 4)
    assert found["groups_with_equal_reward"] == 0 and found["groups_with_equal_success"] == 1


def test_a_review_is_repeatable_and_shows_paid_failures():
    class Data:
        rows = {name: prompt_after("triage/read_owner") for name in GROUPS}  # noqa: RUF012

    ordered = regroup(fixture(), GROUPS, SIZE)
    found = review(ordered, Data, 100, 20, 3407)
    assert len(found["sampled"]) == 20 and found == review(ordered, Data, 100, 20, 3407)
    assert found["sampled"] != review(ordered, Data, 200, 20, 3407)["sampled"]
    paid = found["paid_failures"]
    assert paid and all(row["total"] > 0 and not row["flags"]["success"] for row in paid)
    assert [row["total"] for row in paid] == sorted((r["total"] for r in paid), reverse=True)


# The curriculum


def plan(**changes):
    rules = Curriculum(screen=10, passes=changes.pop("passes", 1), **changes)
    return Plan(rules, [f"p{i}" for i in range(25)], 7, 2)


def test_only_mixed_prompts_advance():
    rules = Curriculum()
    assert [admits(wins, rules) for wins in (0, 1, 4, 7, 8)] == [False, True, True, True, False]
    walk = plan()
    counts = dict(zip(walk.candidates(), (0, 1, 4, 7, 8, 0, 0, 0, 0, 2), strict=True))
    epoch = walk.admit(0, counts)
    assert sorted(epoch.admitted) == sorted(n for n, wins in counts.items() if 0 < wins < 8)
    assert epoch.updates == 2 and epoch.end == 2
    assert sorted(epoch.prompts(0) + epoch.prompts(1)) == sorted(epoch.admitted)
    assert walk.covers(1) and not walk.covers(2)


def test_nothing_mixed_stops_and_reports_the_distribution():
    walk = plan()
    names = walk.candidates()
    with pytest.raises(NothingToPractiseError, match=r"0 of 10 .*'0': 7.*'8': 3"):
        walk.admit(0, {name: 8 if i < 3 else 0 for i, name in enumerate(names)})
    with pytest.raises(NothingToPractiseError, match=r"1 of 10 prompts are mixed, 2 are needed"):
        walk.admit(0, {name: 4 if i == 0 else 0 for i, name in enumerate(names)})
    assert walk.epochs == []


def test_epochs_walk_through_all_prompts_before_repeating():
    walk, seen = plan(passes=2), []
    update = 0
    for _ in range(5):
        names = walk.candidates()
        assert len(set(names)) == 10
        seen += names
        epoch = walk.admit(update, dict.fromkeys(names, 3))
        assert epoch.updates == 10 and all(epoch.order.count(n) == 2 for n in names)
        update = epoch.end
    assert set(seen[:30]) == set(walk.ids) and len(set(seen[:25])) == 25


@pytest.mark.parametrize("mixed", [2, 3, 5, 7])
def test_no_update_practises_a_prompt_twice(mixed):
    """With two passes, the last group of one and the first of the next could be the same prompt."""
    walk = plan(passes=2)
    names = walk.candidates()
    epoch = walk.admit(0, {name: 3 if i < mixed else 0 for i, name in enumerate(names)})
    assert epoch.updates == 2 * (mixed // 2)
    assert all(len(set(epoch.prompts(u))) == 2 for u in range(epoch.updates))


def test_the_curriculum_survives_a_round_trip():
    walk = plan()
    walk.admit(0, dict.fromkeys(walk.candidates(), 3))
    other = plan()
    other.restore(walk.dump())
    assert other.epochs == walk.epochs and other.candidates() == walk.candidates()
    foreign = Plan(walk.rules, ["q"], 7, 2)
    with pytest.raises(ValueError, match="does not have"):
        foreign.restore(walk.dump())


@pytest.mark.parametrize(("lowest", "highest"), [(1, 8), (5, 4)])
def test_a_filter_must_exclude_uniform_groups(lowest, highest):
    with pytest.raises(ValueError, match="neither always pass"):
        Curriculum(lowest=lowest, highest=highest)
