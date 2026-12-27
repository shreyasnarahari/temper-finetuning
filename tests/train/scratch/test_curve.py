# ruff: noqa: E402
"""The curve comparison on a toy model: equal arms, equal inputs, and gaps that would be seen."""

import copy
import json

import pytest

pytest.importorskip("peft", reason="needs the parity group")
pytestmark = pytest.mark.trainer

import torch
from temper_sandbox.core.records import Message
from temper_train.data.collate import collate
from temper_train.data.masking import build
from temper_train.scratch import curve
from temper_train.scratch.dpo_loss import token_log_probs
from tinymodels import tiny
from trainkit import ROOT, toy_families

SHIPPED = curve.load_curve(ROOT / "configs" / "train" / "curve_smollm3.yaml")
CONFIG = SHIPPED.model_copy(
    update={"rows": 12, "micro_batch": 2, "learning_rate": 0.01, "rank": 2, "alpha": 4}
)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    family = toy_families(tmp_path_factory.mktemp("families"))["ministral-3-14b"]
    texts = ["Which city?", "I cannot do that.", "Please give me the date.", "No."]
    return [
        build(
            family,
            [
                Message(role="user", content=f"request {n}"),
                Message(role="assistant", content=texts[n % 4]),
            ],
            [],
        )
        for n in range(12)
    ]


@pytest.fixture(scope="module")
def base():
    return tiny("smollm3-3b", 300)


@pytest.fixture(scope="module")
def arms(tmp_path_factory, data, base):
    root = tmp_path_factory.mktemp("arms")
    ids = [f"row-{n}" for n in range(12)]
    for kind in curve.IMPLEMENTATIONS:
        curve.train(copy.deepcopy(base), CONFIG, kind, ids, data, 0, root / kind)
    return root


def test_both_arms_give_the_same_curve(arms):
    result = curve.compare_curves(arms / "scratch", arms / "peft", CONFIG)
    assert result["updates"] == 3
    assert result["first_differing_input"] is None
    assert result["max_loss_difference"] <= 1e-5
    assert result["first_gradients"]["layers"] == 8 * 7
    assert result["first_gradients"]["max_difference"] <= 1e-6
    assert result["first_gradients"]["largest_gradient"] > 0
    assert result["loss_last"][0] < result["loss_first"][0]


def test_a_gap_or_another_input_is_reported(arms, tmp_path):
    for kind in curve.IMPLEMENTATIONS:
        (tmp_path / kind).mkdir()
        for path in (arms / kind).iterdir():
            (tmp_path / kind / path.name).write_bytes(path.read_bytes())
    path = tmp_path / "peft" / "trace.jsonl"
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    rows[1]["loss"] += 0.5
    rows[2]["input_ids"][0] = "another"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), "utf-8")
    result = curve.compare_curves(tmp_path / "scratch", tmp_path / "peft", CONFIG)
    assert result["first_update_over_threshold"] == 2
    assert result["first_input_ids_over_threshold"] == rows[1]["input_ids"]
    assert result["first_differing_input"] == {"update": 3, "key": "input_ids"}


def test_projecting_fewer_positions_does_not_change_the_loss(data, base):
    batch = collate([vars(example) for example in data[:4]], pad=0)
    with torch.no_grad():
        inputs = {name: batch[name] for name in ("input_ids", "attention_mask")}
        values, _ = token_log_probs(base(**inputs).logits, batch["labels"])
        short = curve.supervised_loss(base, batch)
    assert float(short) == pytest.approx(float(-values.sum()), abs=1e-3)


def test_the_starting_adapter_belongs_to_the_layer_name():
    first = curve.starting_weights([("a", 6), ("b", 6)], 2, 1)
    again = curve.starting_weights([("b", 6), ("a", 6)], 2, 1)
    assert torch.equal(first["a"], again["a"]) and not torch.equal(first["a"], first["b"])


def test_the_shipped_comparison():
    assert (SHIPPED.rows, SHIPPED.updates, SHIPPED.dtype) == (1000, 125, "bf16")
    rates = [curve._rate(update, SHIPPED) for update in range(1, 126)]
    assert max(rates) == rates[3] == SHIPPED.learning_rate
    assert rates[0] < rates[1] and rates[-1] < 1e-7


def test_the_plot_shows_both_arms_and_the_largest_gap(arms):
    import xml.etree.ElementTree as ElementTree

    text = curve.draw(arms, CONFIG)
    root = ElementTree.fromstring(text)
    lines = [node for node in root.iter() if node.tag.endswith("polyline")]
    assert [len(line.get("points").split()) for line in lines] == [3, 3, 3]
    assert "Scratch LoRA" in text and "PEFT" in text and "Absolute difference" in text
