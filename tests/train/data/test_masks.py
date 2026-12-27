"""The same example alone, padded and packed gives the same loss. Needs torch."""

import pytest

pytest.importorskip("torch")

import torch
from temper_sandbox.core.records import Message
from temper_train.data.collate import collate
from temper_train.data.masking import IGNORE, build
from temper_train.scratch.dpo_loss import token_log_probs
from trainkit import FILES, toy_families

TEXTS = {"short": "Yes.", "long": "It is on, and it has been on since the last release."}


@pytest.fixture(scope="module")
def examples(tmp_path_factory):
    families = toy_families(tmp_path_factory.mktemp("families"))
    return {
        name: {
            key: build(
                families[name],
                [Message(role="user", content=f"{key}?"), Message(role="assistant", content=text)],
                [],
            )
            for key, text in TEXTS.items()
        }
        for name in FILES
    }


def test_padding_on_either_side_keeps_the_recorded_ids_and_labels(examples):
    for found in examples.values():
        rows = [vars(example) for example in found.values()]
        for side in ("left", "right"):
            batch = collate(rows, pad=7, side=side, multiple=8)
            assert batch["input_ids"].shape[1] % 8 == 0
            for index, example in enumerate(found.values()):
                real = batch["attention_mask"][index].bool()
                assert batch["input_ids"][index][real].tolist() == example.input_ids
                assert batch["labels"][index][real].tolist() == example.labels
                assert set(batch["labels"][index][~real].tolist()) <= {IGNORE}
                assert set(batch["input_ids"][index][~real].tolist()) <= {7}


def test_a_row_with_uneven_columns_is_refused():
    with pytest.raises(ValueError, match="differ in length"):
        collate([{"input_ids": [1, 2], "labels": [1]}], pad=0)


@pytest.mark.trainer
@pytest.mark.parametrize("name", sorted(FILES))
def test_loss_alone_padded_and_packed(examples, name):
    pytest.importorskip("transformers", reason="needs the parity group")
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=300,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=512,
            attn_implementation="eager",
        )
    ).eval()

    def loss(ids, labels, **options):
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids]), **options).logits
        values, scored = token_log_probs(logits, torch.tensor([labels]))
        return values, scored

    first, second = examples[name]["long"], examples[name]["short"]
    values, scored = loss(second.input_ids, second.labels)
    alone, count = float(-values.sum()), int(scored.sum())
    assert count == second.supervised

    for side in ("left", "right"):
        batch = collate([vars(first), vars(second)], pad=0, side=side)
        positions = (batch["attention_mask"].cumsum(dim=1) - 1).clamp(min=0)
        with torch.no_grad():
            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                position_ids=positions,
            ).logits
        padded, kept = token_log_probs(logits, batch["labels"])
        assert int(kept[1].sum()) == count
        assert float(-padded[1].sum()) == pytest.approx(alone, abs=1e-4)

    # Packed behind a neighbor: restarted positions and a mask that keeps the two apart.
    size, border = len(first.input_ids) + len(second.input_ids), len(first.input_ids)
    ids, labels = first.input_ids + second.input_ids, first.labels + second.labels
    positions = torch.tensor([[*range(border), *range(size - border)]])
    allowed = torch.ones(size, size, dtype=torch.bool).tril()
    allowed[border:, :border] = False
    blocks = torch.zeros(size, size).masked_fill(~allowed, torch.finfo(torch.float32).min)
    values, scored = loss(ids, labels, position_ids=positions, attention_mask=blocks[None, None])
    assert int(scored[0, border - 1 :].sum()) == count
    assert float(-values[0, border - 1 :].sum()) == pytest.approx(alone, abs=1e-4)

    # Restarted positions alone do not separate them, which is why packing stays off.
    values, _ = loss(ids, labels, position_ids=positions)
    assert abs(float(-values[0, border - 1 :].sum()) - alone) > 1e-3
