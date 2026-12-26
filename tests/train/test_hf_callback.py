# ruff: noqa: E402
"""HubCheckpointCallback inside a real Hugging Face Trainer. Needs the parity group."""

import pytest

transformers = pytest.importorskip("transformers", reason="needs the parity group")
pytestmark = pytest.mark.trainer

import torch
from fake_hub import FakeHub
from temper_train.checkpoint import CheckpointWriter, complete_steps, restore_latest
from temper_train.hub_ckpt import HubCheckpointCallback, should_save
from temper_train.store import HubStore

IDENTITY = {"config": "tiny", "seed": 0}
STEPS = 8


def trainer(output, hub, attempt, restored=None, stop_at=None):
    transformers.set_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=32,
        attention_dropout=0.1,  # makes the loss depend on the restored random state
    )
    generator = torch.Generator().manual_seed(1)
    rows = [torch.randint(3, 64, (12,), generator=generator) for _ in range(24)]
    store = HubStore("example/temper-ckpt", "r", api=hub)
    writer = CheckpointWriter(store, attempt_id=attempt, identity=IDENTITY, restored=restored)
    callback = HubCheckpointCallback(
        writer, rows_per_update=4, dataset_rows=24, every=100, milestones=frozenset({4})
    )

    class StopAt(transformers.TrainerCallback):
        # Fires between two microbatches, which is where a real signal usually lands.
        def on_substep_end(self, args, state, control, **kwargs):
            if state.global_step == stop_at:
                callback.request_stop()

    arguments = transformers.TrainingArguments(
        output_dir=str(output),
        max_steps=STEPS,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=1e-2,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        disable_tqdm=True,
        seed=0,
    )
    return transformers.Trainer(
        model=transformers.LlamaForCausalLM(config),
        args=arguments,
        train_dataset=[{"input_ids": row, "labels": row} for row in rows],
        callbacks=[StopAt(), callback],
    )


def losses(run):
    return {entry["step"]: entry["loss"] for entry in run.state.log_history if "loss" in entry}


def test_a_real_trainer_resumes_from_the_hub_checkpoint(tmp_path):
    control = trainer(tmp_path / "control", FakeHub(), "c1")
    control.train()

    hub = FakeHub()
    first = trainer(tmp_path / "a1", hub, "a1", stop_at=5)
    first.train()
    assert first.state.global_step == 6, "the request is honoured at the next optimizer boundary"

    store = HubStore("example/temper-ckpt", "r", api=hub)
    assert complete_steps(store) == [4, 6]
    restored = restore_latest(store, tmp_path / "restored", IDENTITY)
    assert restored.step == 6
    assert restored.manifest["rng_files"] == ["rng_state.pth"]

    second = trainer(tmp_path / "a2", hub, "a2", restored=restored)
    second.train(resume_from_checkpoint=str(restored.directory))
    expected, actual = losses(control), losses(second)
    assert sorted(expected) == list(range(1, STEPS + 1))
    for step in (7, 8):
        assert actual[step] == pytest.approx(expected[step], abs=1e-4)


def test_save_schedule():
    saved = [step for step in range(1, 601) if should_save(step, 200, frozenset({375}))]
    assert saved == [50, 200, 375, 400, 600]
