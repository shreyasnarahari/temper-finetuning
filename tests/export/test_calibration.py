import random

import calibration
import pytest
from artifacts import BuildError
from calibration import QUOTAS, Row, check_eligible, choose, describe, kinds_of
from conversations import CASES
from policykit import NOTHING, imported, triage
from temper_engine.overlap import EvaluationIndex
from temper_sandbox.core.records import Message
from temper_sandbox.domains import load_domain

KINDS = [*QUOTAS, "single"]


def pool(count=600):
    return [
        Row(f"r{n:04d}", "temper", 100 + n % 900, frozenset({KINDS[n % 7], KINDS[(n * 3) % 7]}))
        for n in range(count)
    ]


def test_every_kind_gets_its_places_and_no_row_two():
    rows = pool()
    chosen = choose(rows, 2048)
    assert {kind: len(group) for kind, group in chosen.items()} == QUOTAS
    ids = [row.row_id for group in chosen.values() for row in group]
    assert len(set(ids)) == len(ids) == 128
    assert all(kind in row.kinds for kind, group in chosen.items() for row in group)


def test_the_choice_does_not_depend_on_the_order_of_the_pool():
    rows = pool()
    shuffled = random.Random(1).sample(rows, len(rows))
    assert choose(rows, 2048) == choose(shuffled, 2048)
    assert choose(rows, 2048) != choose(rows, 2048, seed=1)


def test_a_shortage_and_rows_beyond_the_limit_are_not_hidden():
    with pytest.raises(BuildError, match="rows are left for"):
        choose(pool(100), 2048)
    assert max(r.tokens for g in choose(pool(3000), 500).values() for r in g) <= 500


@pytest.mark.parametrize(
    ("case", "kinds"),
    [
        ("final answer", {"no_call"}),
        ("call, result and answer", {"single"}),
        ("parallel calls", {"parallel"}),
        ("two user turns", {"multi_step"}),
    ],
)
def test_kinds_follow_from_the_conversation(case, kinds):
    assert kinds_of(CASES[case], [], 100, 2048) == kinds
    assert kinds_of(CASES[case], ["error_recovery"], 1536, 2048) == kinds | {"recovery", "long"}


def test_the_manifest_holds_no_text():
    document = describe(choose(pool(), 2048), model="m")
    assert document["rows"] == 128 and len(document["ids_sha256"]) == 64
    assert set(document["chosen"]["single"][0]) == {"row_id", "tokens"}


def test_evaluation_text_and_other_splits_are_refused():
    row = imported(1)
    check_eligible([row], lambda r: r.prompt, NOTHING)
    copied = EvaluationIndex([("ifeval", "7", row.prompt[0].content)])
    with pytest.raises(BuildError, match="overlaps with ifeval 7"):
        check_eligible([row], lambda r: r.prompt, copied)


def test_the_held_out_domain_never_calibrates():
    from types import SimpleNamespace

    from temper_sandbox.core.splits import SplitError
    from temper_sandbox.core.storage import AttemptEnvelope

    domain = load_domain("pr_review")
    name = sorted(domain.templates)[0]
    task = domain.task(name, 1_200_000, "heldout")
    record = AttemptEnvelope.model_construct(task=task, trajectory=SimpleNamespace(messages=[]))
    with pytest.raises((BuildError, SplitError)):
        check_eligible([record], lambda r: [Message(role="user", content="x")], NOTHING)
    assert triage()[1].domain != calibration.HELDOUT_DOMAIN
