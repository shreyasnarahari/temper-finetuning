# ruff: noqa: E402
"""The qualification step on a toy model: what passes, what fails and what is left untouched."""

import pytest

pytest.importorskip("trl", reason="needs the parity group")
pytestmark = pytest.mark.trainer

import torch
from conversations import CASES, Tool
from temper_train import qualify
from temper_train.config import SftConfig
from temper_train.models import attach
from temper_train.sft import prepare
from tinymodels import tiny
from trainkit import toy_families


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    family = toy_families(tmp_path_factory.mktemp("families"))["gemma-4-e4b"]
    config = SftConfig.model_validate(
        {
            "run": "toy",
            "family": "gemma-4-e4b",
            "loader": "transformers",
            "base": {"repository": "toy/e4b", "revision": "a" * 40, "storage": "bf16"},
            "data": {"mixture": "m", "parent": "p", "subset": "all", "rows": 6},
            "adapter": {"rank": 8, "alpha": 16},
            "optimizer": {"name": "adamw_torch", "learning_rate": 0.001},
            "context": 2048,
            "micro_batch": 2,
            "accumulation": 1,
            "epochs": 1,
        }
    )
    names = sorted(CASES)
    # Two rows with one prompt and different replies could never both be learned.
    rows = [
        [
            m.model_copy(update={"content": f"{name}: {m.content}"}) if m.role == "user" else m
            for m in CASES[name]
        ]
        for name in names
    ]
    data = prepare(config, names, [(row, [Tool]) for row in rows], family)
    model = tiny("gemma-4-e4b", family.tokenizer.get_vocab_size())
    return config, data, attach(model, config)


def test_an_untrained_model_cannot_qualify(world, tmp_path):
    config, data, loaded = world
    report = qualify.qualify(
        config, data, tmp_path, loader=lambda _: loaded, rows=2, epochs=2, learning_rate=0.01
    )
    checks = report["checks"]
    assert report["passed"] is False
    assert checks["known_answer"]["passed"] is False
    assert set(checks["known_answer"]["replies_by_cache"]) == {"True", "False"}
    assert checks["overfit"]["passed"] is False and checks["overfit"]["failures"]
    assert checks["overfit"]["rows_with_calls"] == 1
    # These do not depend on what the weights know.
    assert checks["cache_independence"] == {"passed": True, "max_logit_difference": 0.0}
    longest = max(len(example.input_ids) for example in data.examples)
    assert checks["longest_rows"]["longest_tokens"] == longest
    assert checks["longest_rows"]["skipped"].startswith("no GPU")
    assert len(checks["longest_rows"]["seconds_per_update"]) == 2
    assert checks["pilot"]["projected_hours"] >= 0
    assert (tmp_path / "qualify.json").exists()


def test_the_overfit_check_accepts_a_model_that_answers_correctly(world, monkeypatch):
    """It must judge the replies, not only the loss."""
    config, data, (model, matches) = world
    targets = {}
    for example in data.examples:
        start, end = example.spans[0]
        ids = example.input_ids
        targets[tuple(ids[:start])] = data.family.tokenizer.decode(
            ids[start:end], skip_special_tokens=False
        )
    monkeypatch.setattr(qualify, "_trial", lambda *a, **k: [{"loss": 5.0}, {"loss": 0.01}])
    monkeypatch.setattr(qualify, "_generate", lambda m, f, prompt, *rest: targets[tuple(prompt)])
    good = qualify.overfit(config, data, lambda _: (model, matches), model, rows=4)
    assert good["passed"] and good["reproduced"] == 4

    monkeypatch.setattr(qualify, "_generate", lambda *a: "I will look into it.<turn|>")
    bad = qualify.overfit(config, data, lambda _: (model, matches), model, rows=4)
    assert not bad["passed"] and bad["last_loss"] == 0.01


@pytest.mark.parametrize("name", ["gemma-4-e4b", "gemma-4-31b"])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_the_cache_setting_changes_neither_logits_nor_gradients(name, checkpointing):
    """The trainer turns the cache off. E4B shares keys and values, so this has to be harmless."""
    model = tiny(name, 128).train()
    if checkpointing:
        model.gradient_checkpointing_enable({"use_reentrant": False})
    ids = torch.randint(3, 120, (2, 40), generator=torch.Generator().manual_seed(0))
    found = []
    for cache in (True, False):
        model.zero_grad()
        output = model(input_ids=ids, labels=ids, use_cache=cache)
        output.loss.backward()
        grads = [p.grad.flatten() for p in model.parameters() if p.grad is not None]
        found.append((output.logits.detach(), torch.cat(grads)))
    assert torch.equal(found[0][0], found[1][0])
    assert torch.equal(found[0][1], found[1][1])
