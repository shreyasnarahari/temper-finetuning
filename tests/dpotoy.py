"""Short preference pairs and settings for a toy Ministral. For the trainer tests."""

from conversations import call, result
from temper_sandbox.core.records import Message
from temper_train import dpo
from temper_train.config import DpoConfig
from temper_train.data import pairs

NAME = "ministral-3-14b"
PAIRS = 10


def config(**changes):
    values = {
        "run": "toy-dpo",
        "family": NAME,
        "loader": "transformers",
        "base": {"repository": "toy/ministral", "revision": "a" * 40, "storage": "bf16"},
        "adapter": {"rank": 2, "alpha": 4},
        "optimizer": {"name": "adamw_torch", "learning_rate": 0.01},
        "context": 512,
        "parent": {
            "run": "toy-sft",
            "step": 1,
            "revision": "b" * 40,
            "adapter_sha256": "c" * 64,
        },
        "sampling": {"dataset": "d", "served_name": "toy"},
        "pairs": {"imports": "i"},
        "data": {"path": "p", "rows": PAIRS},
        "accumulation": 4,
        "warmup_share": 0.3,
        "diagnostic": {"pairs": 4, "every": 1},
    }
    return DpoConfig.model_validate({**values, **changes})


def short_pair(family, number):
    """The shape of a real pair in few tokens: a shared call, then branches with own results.

    test_pairs.py covers pairs of real episodes. Here only the trainer is under test.
    """
    key = "k" * (1 + number % 3)
    prompt = [
        Message(role="user", content=f"q{number}"),
        Message(role="assistant", tool_calls=[call(1, 0, key)]),
        result(1, 0, "{}"),
    ]
    good = [Message(role="assistant", tool_calls=[call(2, 0, "on")]), result(2, 0, '{"on":1}')]
    good.append(Message(role="assistant", content="ok"))
    bad = [Message(role="assistant", content="no" * (1 + number % 4))]
    if number % 2:  # the longer way to the same result
        again = [Message(role="assistant", tool_calls=[call(2, 0, key)]), result(2, 0, "{}")]
        bad = [*again, Message(role="assistant", content="ok")]
    return pairs.tokenize(family, prompt, good, bad, [])


def pair_set(family):
    numbers = range(PAIRS)
    reasons = ["fewer_steps" if number % 2 else "success_vs_fail" for number in numbers]
    examples = [short_pair(family, number) for number in numbers]
    ids = [f"pair-{number}" for number in numbers]
    return dpo.prepare_pairs(config(), ids, examples, reasons, family)
