"""Direct preference optimization of an SFT adapter.

The policy is the base model with the adapter. The reference is the same base with the adapter
switched off, so no second copy of the weights exists. TRL would instead copy the adapter it is
given and compare against that copy, which is a different objective. The copy is removed here.
"""

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import isclose
from pathlib import Path
from typing import Any

import torch
from temper_engine.dataset import MANIFEST, ids_sha256
from temper_sandbox.core.hashing import stable_hash
from temper_sandbox.core.splits import require_trainable
from temper_sandbox.domains import DOMAINS, load_domain
from torch import Tensor

from .checkpoint import Restored
from .config import BRANCHED, ConfigError, DpoConfig
from .data.collate import collate
from .data.families import TextFamily, load_specs, open_family
from .data.masking import IGNORE
from .data.pairs import PairExample, read_pairs, tokenize_row
from .halting import StopFlag
from .hub_ckpt import TrainerCallback
from .identity import differences
from .models import inventory
from .parents import Loader, adapter_state, adapters_enabled, fetch_checkpoint
from .runs import Monitor, Run, TrainingHaltedError, common_arguments, execute, precision
from .scratch.dpo_loss import dpo_loss
from .sft import wrap_tokenizer
from .store import CheckpointStore

PANEL = "panel"
DECLINES = 3  # panel scores in a row that must fall before anyone is told


@dataclass(frozen=True)
class PairSet:
    ids: list[str]
    order_sha256: str
    examples: list[PairExample]
    reasons: list[str]
    family: TextFamily


def load_pairs(config: DpoConfig, root: Path, family: TextFamily | None = None) -> PairSet:
    """Tokenize the pairs in their stored order. No branch is ever cut to fit."""
    if not (root / config.data.path / MANIFEST).exists():
        raise ConfigError(f"{root / config.data.path} is missing; build or download it first")
    rows, order = read_pairs(root / config.data.path)
    if config.data.order_sha256 not in (None, order):
        raise ConfigError(f"the pair order is {order}, the config pins {config.data.order_sha256}")
    if len(rows) != config.rows:
        raise ConfigError(f"{config.data.path} has {len(rows)} pairs, not {config.rows}")
    for row in rows:
        _require_trainable_pair(row.pair.task_id)
    family = family or open_family(load_specs(root / config.families)[config.family])
    examples = [tokenize_row(family, row) for row in rows]
    for row, example in zip(rows, examples, strict=True):
        if example.counts != row.tokens:
            raise ConfigError(f"{row.pair.pair_id} no longer renders as it did when it was built")
    return prepare_pairs(
        config, [row.pair.pair_id for row in rows], examples, [r.pair.reason for r in rows], family
    )


def prepare_pairs(
    config: DpoConfig,
    ids: Sequence[str],
    examples: Sequence[PairExample],
    reasons: Sequence[str],
    family: TextFamily,
) -> PairSet:
    for name, example in zip(ids, examples, strict=True):
        if example.longest > config.context:
            raise ConfigError(f"{name} has {example.longest} tokens, over {config.context}")
    return PairSet(list(ids), ids_sha256(ids), list(examples), list(reasons), family)


def collate_pairs(rows: Sequence[Mapping[str, Any]], pad: int) -> dict[str, Tensor]:
    """All chosen branches, then all rejected ones, with our own mask.

    TRL's collator scores every token after the prompt, tool results included.
    """
    halves = [
        {"input_ids": row[f"{side}_ids"], "labels": row[f"{side}_labels"]}
        for side in ("chosen", "rejected")
        for row in rows
    ]
    batch = collate(halves, pad)
    batch["completion_mask"] = (batch.pop("labels") != IGNORE).long()
    batch["row_index"] = torch.tensor([row["row_index"] for row in rows])
    return batch


def _row(example: PairExample, index: int) -> dict[str, Any]:
    return {
        "row_index": index,
        "chosen_ids": example.chosen.input_ids,
        "chosen_labels": example.chosen.labels,
        "rejected_ids": example.rejected.input_ids,
        "rejected_labels": example.rejected.labels,
    }


# Scoring passes


@dataclass(frozen=True)
class Pass:
    """One forward pass of the trainer: in which state it ran, and what each row scored."""

    adapter: bool
    gradient: bool
    sums: Tensor
    tokens: list[int]


class Watch:
    """Sees every scoring pass of the model, so nothing relies on what the trainer reports."""

    def __init__(self, model: Any) -> None:
        self.passes: list[Pass] = []
        model.register_forward_hook(self._seen, with_kwargs=True)

    def _seen(self, model: Any, args: Any, kwargs: Mapping[str, Any], output: Any) -> None:
        if not kwargs.get("fused_lm_head"):
            return
        scored = kwargs["labels"][:, 1:] != IGNORE
        self.passes.append(
            Pass(
                adapter=adapters_enabled(model),
                gradient=torch.is_grad_enabled(),
                sums=output.log_probs.detach().double().sum(dim=1).cpu(),
                tokens=scored.sum(dim=1).tolist(),
            )
        )

    def take(self) -> list[Pass]:
        found, self.passes = self.passes, []
        return found


def score_pairs(model: Any, watch: Watch, batch: Mapping[str, Tensor]) -> tuple[Pass, Pass]:
    """Policy and reference scores of one batch, without gradients or dropout."""
    labels = batch["input_ids"].masked_fill(batch["completion_mask"] == 0, IGNORE)
    device = next(model.parameters()).device
    inputs = {
        "input_ids": batch["input_ids"].to(device),
        "attention_mask": batch["attention_mask"].to(device),
        "labels": labels.to(device),
        "use_cache": False,
        "fused_lm_head": True,
    }
    training = model.training
    model.eval()
    watch.take()
    try:
        with torch.no_grad():
            model(**inputs)
            with model.disable_adapter():
                model(**inputs)
    finally:
        model.train(training)
    policy, reference = watch.take()
    if not policy.adapter or reference.adapter or not adapters_enabled(model):
        raise TrainingHaltedError("the adapter was not switched as expected")
    return policy, reference


def pair_scores(
    names: Sequence[str], policy: Pass, reference: Pass, beta: float
) -> list[dict[str, Any]]:
    """One record per pair. Sums decide the loss. Means per token allow comparing lengths."""
    count = len(names)
    records = []
    for i, name in enumerate(names):
        chosen, rejected = float(policy.sums[i]), float(policy.sums[count + i])
        base_chosen, base_rejected = float(reference.sums[i]), float(reference.sums[count + i])
        tokens = policy.tokens[i], policy.tokens[count + i]
        records.append(
            {
                "pair_id": name,
                "policy_chosen": chosen,
                "policy_rejected": rejected,
                "reference_chosen": base_chosen,
                "reference_rejected": base_rejected,
                "chosen_tokens": tokens[0],
                "rejected_tokens": tokens[1],
                "chosen_per_token": chosen / tokens[0],
                "rejected_per_token": rejected / tokens[1],
                "margin": beta * ((chosen - base_chosen) - (rejected - base_rejected)),
            }
        )
    return records


def _means(records: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    count = len(records)
    names = ("policy_chosen", "policy_rejected", "chosen_per_token", "rejected_per_token", "margin")
    found = {name: sum(record[name] for record in records) / count for name in names}
    return found | {"accuracy": sum(record["margin"] > 0 for record in records) / count}


# The diagnostic panel


def panel_rows(data: PairSet, count: int, seed: int) -> list[int]:
    """Different pairs, spread evenly over the reasons, the same ones for the whole run."""
    queues: dict[str, list[int]] = {}
    first = {name: index for index, name in reversed(list(enumerate(data.ids)))}
    for index in sorted(first.values(), key=lambda i: stable_hash([seed, "panel", data.ids[i]])):
        queues.setdefault(data.reasons[index], []).append(index)
    chosen: list[int] = []
    while len(chosen) < min(count, len(first)):
        for reason in sorted(queues):
            if queues[reason] and len(chosen) < count:
                chosen.append(queues[reason].pop(0))
    return chosen


def displaced(history: Sequence[Mapping[str, Any]], declines: int = DECLINES) -> bool:
    """Whether both likelihoods fell in each of the last `declines` panel scores."""
    recent = list(history)[-(declines + 1) :]
    if len(recent) <= declines:
        return False
    return all(
        later[key] < earlier[key]
        for key in ("chosen_per_token", "rejected_per_token")
        for earlier, later in pairwise(recent)
    )


def _same_reference(
    left: Sequence[tuple[float, float]], right: Sequence[tuple[float, float]]
) -> bool:
    """GPU reductions can drift a little while the adapter stays disabled."""
    if len(left) != len(right):
        return False
    return all(
        isclose(a, c, rel_tol=1e-5, abs_tol=1e-4) and isclose(b, d, rel_tol=1e-5, abs_tol=1e-4)
        for (a, b), (c, d) in zip(left, right, strict=True)
    )


def _require_trainable_pair(task_id: str) -> None:
    parts = task_id.split("/")
    if len(parts) != 3 or parts[0] not in DOMAINS or not parts[2].isdigit():
        return
    try:
        require_trainable(load_domain(parts[0]).task(parts[1], int(parts[2]), "train"))
    except Exception as error:
        raise ConfigError(f"{task_id} cannot be trained on: {error}") from error


class Panel(TrainerCallback):
    """Scores the panel now and then, and proves each time that the reference did not move.

    The scores live in the trainer's own history, so they survive a resume.
    """

    def __init__(self, run: Run, data: PairSet, model: Any, watch: Watch) -> None:
        config = run.config
        assert isinstance(config, DpoConfig)
        self.run, self.data, self.model, self.watch = run, data, model, watch
        self.beta, self.every = config.beta, config.diagnostic.every
        self.rows = panel_rows(data, config.diagnostic.pairs, config.seed)
        self.reference: list[tuple[float, float]] | None = None

    def measure(self) -> dict[str, Any]:
        pad = self.data.family.token_id(self.data.family.spec.pad)
        records = []
        for index in self.rows:
            batch = collate_pairs([_row(self.data.examples[index], index)], pad)
            scores = score_pairs(self.model, self.watch, batch)
            records += pair_scores([self.data.ids[index]], *scores, self.beta)
        reference = [(r["reference_chosen"], r["reference_rejected"]) for r in records]
        if self.reference is None:
            self.reference = reference
        if not _same_reference(reference, self.reference):
            raise TrainingHaltedError("the reference changed, so the base model is not frozen")
        return _means(records) | {"pairs": len(records)}

    def _record(self, state: Any, control: Any) -> None:
        row = {"step": state.global_step, PANEL: self.measure()}
        # A resumed run starts at a step that the attempt before has already scored. A second equal
        # score would look like a decline that ended. For a branch it is just that: a new objective
        # starts a new series.
        scored = any(PANEL in e and e["step"] == row["step"] for e in state.log_history)
        if not scored or self.run.branched:
            state.log_history.append(row)
        history = [entry[PANEL] for entry in state.log_history if PANEL in entry]
        alarm = displaced(history)
        self.run.append("panel.jsonl", {"step": row["step"], **row[PANEL], "displaced": alarm})
        if alarm:
            # A person has to look at masks and outputs. The checkpoint is where a branch can start.
            control.should_save = True

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self._record(state, control)
        control.should_save = False

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        if state.global_step % self.every == 0 or state.global_step == self.run.config.updates:
            self._record(state, control)
        return control


# The trainer


def _describe(run: Run, logs: Mapping[str, Any], step: int) -> dict[str, Any]:
    config, window = run.config, run.window
    assert isinstance(config, DpoConfig)
    for record in window:
        run.append("pairs.jsonl", {"update": step, **record})
    return {
        "input_ids": [record["pair_id"] for record in window],
        "supervised_tokens": sum(r["chosen_tokens"] + r["rejected_tokens"] for r in window),
        "rows": min(step * config.effective_batch, config.rows),
        **_means(window),
    }


def _arguments(config: DpoConfig, output: Path, kind: str) -> Any:
    from trl import DPOConfig

    return DPOConfig(
        **common_arguments(config, output, kind),
        per_device_train_batch_size=config.micro_batch,
        gradient_accumulation_steps=config.accumulation,
        lr_scheduler_type="cosine",
        warmup_steps=config.warmup_updates,
        beta=config.beta,
        loss_type=list(config.loss_types),
        loss_weights=list(config.loss_weights),
        max_length=None,
        # TRL's cache of reference scores is keyed by the dataset and the weights, not by our mask.
        precompute_ref_log_probs=False,
    )


def drop_copied_reference(model: Any, before: Mapping[str, Tensor]) -> None:
    """Leave exactly the adapter that was handed in, with the weights it had."""
    for name in [name for name in model.peft_config if name != "default"]:
        model.delete_adapter(name)
    model.set_adapter("default")
    after = adapter_state(model)
    if after.keys() != before.keys():
        raise ConfigError("the trainer changed which tensors can be trained")
    if any(not torch.equal(after[name], before[name].to(after[name])) for name in before):
        raise ConfigError("the trainer changed the weights of the parent adapter")


def make_trainer(model: Any, config: DpoConfig, data: PairSet, run: Run, kind: str) -> Any:
    from datasets import Dataset
    from torch.utils.data import SequentialSampler
    from trl import DPOTrainer

    pad = data.family.token_id(data.family.spec.pad)
    before = adapter_state(model)

    class PairTrainer(DPOTrainer):  # type: ignore[misc]
        """Uses our tokens, mask and order, and checks each update against the scratch loss."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            drop_copied_reference(self.model, before)
            self.watch = Watch(self.model)

        def _prepare_dataset(self, dataset: Any, *args: Any, **kwargs: Any) -> Any:
            return dataset

        def _get_train_sampler(self, train_dataset: Any = None) -> Any:
            return SequentialSampler(train_dataset or self.train_dataset)

        def compute_loss(self, model: Any, inputs: Any, *args: Any, **kwargs: Any) -> Any:
            rows = inputs.pop("row_index").tolist()
            self.watch.take()
            loss = super().compute_loss(model, inputs, *args, **kwargs)
            passes = self.watch.take()
            if [(p.adapter, p.gradient) for p in passes] != [(True, True), (False, False)]:
                states = [(p.adapter, p.gradient) for p in passes]
                raise TrainingHaltedError(f"expected policy, then reference, but saw {states}")
            if not adapters_enabled(self.model):
                raise TrainingHaltedError("the adapter stayed off after scoring the reference")
            policy, reference = passes
            examples = [data.examples[row] for row in rows]
            expected = [e.chosen.supervised for e in examples]
            expected += [e.rejected.supervised for e in examples]
            if policy.tokens != expected or reference.tokens != expected:
                raise TrainingHaltedError("the trainer scored other tokens than the pairs define")
            self._compare(loss, policy, reference)
            names = [data.ids[row] for row in rows]
            run.window += pair_scores(names, policy, reference, config.beta)
            return loss

        def _compare(self, loss: Tensor, policy: Pass, reference: Pass) -> None:
            ours = dpo_loss(*policy.sums.chunk(2), *reference.sums.chunk(2), beta=config.beta).loss
            total = 0.0
            for kind, weight in zip(config.loss_types, config.loss_weights, strict=True):
                half = len(policy.tokens) // 2
                chosen = -float(policy.sums[:half].sum()) / sum(policy.tokens[:half])
                total += weight * (float(ours) if kind == "sigmoid" else chosen)
            if abs(total - float(loss.detach())) > 1e-2 * max(1.0, abs(total)):
                raise TrainingHaltedError(f"the trainer's loss is {float(loss)}, ours {total}")

    trainer = PairTrainer(
        model=model,
        args=_arguments(config, run.output, kind),
        train_dataset=Dataset.from_list([_row(e, i) for i, e in enumerate(data.examples)]),
        data_collator=lambda rows: collate_pairs(rows, pad),
        processing_class=wrap_tokenizer(data.family),
        callbacks=[Monitor(run, _describe)],
    )
    # Before the callback that uploads, so that a panel score is part of the checkpoint.
    trainer.add_callback(Panel(run, data, trainer.model, trainer.watch))
    trainer.add_callback(run.saver)
    return trainer


def branch_point(
    config: DpoConfig, identity: dict[str, Any], source: CheckpointStore, target: Path
) -> Restored:
    """The checkpoint that a changed objective continues from. Nothing else may have changed."""
    assert config.branch is not None
    found = fetch_checkpoint(source, config.branch.step, config.branch.revision, target)
    changed = differences(found.manifest["training_identity"], identity)
    other = [name for name in changed if name.removeprefix("config.") not in BRANCHED]
    if other:
        raise ConfigError(f"a branch may only change {sorted(BRANCHED)}, not {other}")
    if not changed:
        raise ConfigError("the branch changes nothing; resume the original run instead")
    return found


def run_dpo(
    config: DpoConfig,
    data: PairSet,
    store: CheckpointStore,
    *,
    loader: Loader,
    attempt_id: str,
    output_dir: Path,
    resume: bool,
    stop_after: int | None = None,
    stop: StopFlag | None = None,
    callbacks: Sequence[Any] = (),
    branch_store: Callable[[str], CheckpointStore] | None = None,
) -> int:
    """`loader` returns the base with the parent adapter in place, see `parents.continued`."""
    identity = config.identity(data.order_sha256, data.family.digests)

    def start(run: Run) -> Any:
        model, matches = loader(config)
        report = inventory(model, matches, config)
        (output_dir / "inventory.json").write_text(json.dumps(report, indent=1) + "\n", "utf-8")
        counts = dict(sorted(Counter(data.reasons).items()))
        (output_dir / "reasons.json").write_text(json.dumps(counts) + "\n", "utf-8")
        return make_trainer(model, config, data, run, precision())

    branch = None
    if config.branch is not None:
        if branch_store is None:
            raise ConfigError("a branch needs access to the run it continues")
        origin = branch_store(config.branch.run)

        def branch() -> Restored:
            return branch_point(config, identity, origin, output_dir / "branch")

    return execute(
        config,
        start,
        store,
        data_sha256=data.order_sha256,
        identity=identity,
        dataset_rows=len(data.ids),
        attempt_id=attempt_id,
        output_dir=output_dir,
        resume=resume,
        stop_after=stop_after,
        stop=stop,
        callbacks=callbacks,
        branch=branch,
    )
