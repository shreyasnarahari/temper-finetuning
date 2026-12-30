# ruff: noqa: E402
"""The checks before a paid run, on toy models. Memory is only measured on a GPU."""

import json

import pytest

pytest.importorskip("trl", reason="needs the parity group")
pytestmark = pytest.mark.trainer

import dpotoy
import grpotoy
import torch
from temper_train import qualify_rl
from temper_train.models import attach
from tinymodels import tiny
from trainkit import toy_families


@pytest.fixture(autouse=True)
def answers(monkeypatch):
    """Random weights know nothing, and the question itself is checked in test_qualify.py."""
    monkeypatch.setattr(qualify_rl, "known_answer", lambda model, family: {"passed": True})


def test_dpo_is_checked_against_plain_logits_and_must_learn(tmp_path):
    family = toy_families(tmp_path / "f")[dpotoy.NAME]

    def loader(settings):
        model, matches = attach(tiny(dpotoy.NAME, family.tokenizer.get_vocab_size()), settings)
        generator = torch.Generator().manual_seed(5)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if ".lora_B." in name:
                    parameter.copy_(0.05 * torch.randn(parameter.shape, generator=generator))
        return model, matches

    data = dpotoy.pair_set(family)
    options = {"clean": 4, "repeats": 10, "learning_rate": 0.02}
    found = qualify_rl.qualify_dpo(dpotoy.config(), data, tmp_path / "q", loader, **options)
    checks = found["checks"]
    assert found["passed"], checks
    assert checks["first_pairs"]["largest_relative_error"] < 1e-4
    assert checks["longest_pairs"]["longest_tokens"] == max(e.longest for e in data.examples)
    assert checks["learns_a_few"]["accuracy"][1] >= 0.95
    assert checks["learns_a_few"]["pairs"] == 4, "every clean pair is scored, not copies of one"
    assert checks["pilot"]["projected_hours"] >= 0
    assert json.loads((tmp_path / "q" / "qualify.json").read_text("utf-8")) == found


def test_grpo_is_measured_with_groups_of_full_length(tmp_path):
    family = toy_families(tmp_path / "f")[grpotoy.NAME]
    data = grpotoy.prompt_set(family)
    parent = grpotoy.parent_adapter(tmp_path / "p", family)
    settings = grpotoy.config()
    found = qualify_rl.qualify_grpo(
        settings,
        data,
        tmp_path / "q",
        grpotoy.loader(family, parent),
        scorer=grpotoy.first_letter,
        updates=2,
    )
    checks = found["checks"]
    assert found["passed"], checks
    full = checks["full_length_groups"]
    assert full["counted_tokens"] == settings.effective_batch * settings.completion_tokens
    assert full["longest_prompt"] == max(map(len, data.tokens.values()))
    assert len(checks["pilot"]["step_success"]) == 2
