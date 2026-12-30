"""Group relative policy optimization on single decisions, scored by the sandbox.

TRL provides generation, batching and the training loop. The advantages and the loss come from
`scratch.grpo_math`, because Unsloth replaces TRL's loss with its own when it is imported, and only
the scratch version was verified in M3. Each batch is used for exactly one update of the policy that
sampled it.
"""

import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from temper_engine.dataset import MANIFEST
from temper_engine.derived import PromptRow
from temper_sandbox.core.rng import derive_seed, make_rng
from temper_sandbox.core.splits import require_trainable
from torch import Tensor

from .config import ConfigError, GrpoConfig
from .data.curriculum import Plan, distribution
from .data.families import TextFamily, load_specs, open_family
from .data.masking import IGNORE
from .data.prompts import prompt_ids, read_prompts, show_prompt
from .halting import StopFlag
from .hub_ckpt import TrainerCallback
from .models import inventory
from .parents import Loader
from .rewards import PARTS, StepScore, replay_prefix, reward_identity, score_turn
from .runs import (
    Monitor,
    Run,
    StoppedInsideUpdateError,
    TrainingHaltedError,
    common_arguments,
    execute,
    precision,
)
from .scratch.grpo_math import clipped_surrogate, dapo_loss, group_advantages, token_ratios
from .sft import wrap_tokenizer
from .store import CheckpointStore

CURRICULUM = "curriculum.json"
Scorer = Callable[[PromptRow, str, bool], StepScore]


@dataclass(frozen=True)
class PromptSet:
    rows: dict[str, PromptRow]
    tokens: dict[str, list[int]]
    ids_sha256: str
    family: TextFamily


def load_prompts(config: GrpoConfig, root: Path, family: TextFamily | None = None) -> PromptSet:
    """Read, render and replay every prompt, so that a data error shows before the run."""
    if not (root / config.data.path / MANIFEST).exists():
        raise ConfigError(f"{root / config.data.path} is missing; build or download it first")
    rows, digest = read_prompts(root / config.data.path)
    if config.data.ids_sha256 not in (None, digest):
        raise ConfigError(f"the prompt list is {digest}, the config pins {config.data.ids_sha256}")
    family = family or open_family(load_specs(root / config.families)[config.family])
    return prepare_prompts(config, rows, digest, family)


def prepare_prompts(
    config: GrpoConfig, rows: Sequence[PromptRow], digest: str, family: TextFamily
) -> PromptSet:
    tokens = {}
    for row in rows:
        require_trainable(row.task)
        replay_prefix(row)
        found = prompt_ids(family, row)
        if len(found) != row.tokens or len(found) > config.prompt_tokens:
            raise ConfigError(f"{row.prompt_id} renders to {len(found)} tokens, not {row.tokens}")
        tokens[row.prompt_id] = found
    return PromptSet({row.prompt_id: row for row in rows}, tokens, digest, family)


def sandbox_scorer(config: GrpoConfig, family: TextFamily) -> Scorer:
    parser = family.spec.parser
    if parser is None:
        raise ConfigError(f"{family.spec.name} has no parser")
    return lambda row, text, truncated: score_turn(
        row, text, family=parser, spec=config.reward, truncated=truncated
    )


def end_tokens(family: TextFamily) -> list[int]:
    """Everything that stops a turn. A call ends with another token than an answer."""
    names = dict.fromkeys((*family.spec.terminators, family.spec.eos))
    return [family.token_id(name) for name in names]


# One update


@dataclass(frozen=True)
class Rollout:
    """One completion and what became of it."""

    prompt_id: str
    slot: int  # within its group
    tokens: list[int]
    text: str
    truncated: bool
    score: StepScore


def regroup(rollouts: Sequence[Rollout], prompts: Sequence[str], size: int) -> list[Rollout]:
    """Every group complete and in order, however the completions arrived.

    A mean over a partial or mixed group would give wrong advantages without any error.
    """
    found = {(rollout.prompt_id, rollout.slot): rollout for rollout in rollouts}
    wanted = [(name, slot) for name in prompts for slot in range(size)]
    missing, foreign = set(wanted) - found.keys(), found.keys() - set(wanted)
    repeated = len(rollouts) - len(found)
    if missing or foreign or repeated:
        raise TrainingHaltedError(
            f"{len(missing)} completions are missing, {len(foreign)} belong to no group and "
            f"{repeated} are repeated"
        )
    return [found[key] for key in wanted]


def advantages_of(rollouts: Sequence[Rollout], size: int) -> Tensor:
    return group_advantages(torch.tensor([r.score.total for r in rollouts]).double(), size).float()


def grpo_step_loss(
    log_probs: Tensor,
    old: Tensor,
    advantages: Tensor,
    mask: Tensor,
    tokens: int,
    config: GrpoConfig,
) -> Tensor:
    """One microbatch's share of the loss over all counted tokens of the update."""
    surrogate = clipped_surrogate(
        token_ratios(log_probs, old), advantages, config.epsilon, config.epsilon_high
    )
    found = dapo_loss(surrogate, mask, batch_tokens=tokens)
    if found.loss is None:  # keeps the graph, and gives zero gradients that the trainer drops
        return (log_probs * 0).sum()
    return found.loss


def summarize_update(rollouts: Sequence[Rollout], size: int) -> dict[str, Any]:
    count = len(rollouts)
    groups = [rollouts[i : i + size] for i in range(0, count, size)]
    totals = [[r.score.total for r in group] for group in groups]
    wins = [sum(r.score.success for r in group) for group in groups]
    lengths = sorted(len(r.tokens) for r in rollouts)

    def share(test: Callable[[Rollout], bool]) -> float:
        return sum(test(r) for r in rollouts) / count

    return {
        "reward": sum(map(sum, totals)) / count,
        "step_success": share(lambda r: r.score.success),
        "parts": {n: sum(r.score.parts[n] for r in rollouts) / count for n in PARTS},
        "call_turns": share(lambda r: r.score.flags["call_turn"]),
        "no_call_violations": share(lambda r: r.score.flags["no_call_violation"]),
        "clarify_violations": share(lambda r: r.score.flags["clarify_violation"]),
        "truncated": share(lambda r: r.truncated),
        "completion_tokens": {"median": lengths[count // 2], "longest": lengths[-1]},
        # Equal rewards teach nothing. Equal success may still differ in the other parts.
        "groups_with_equal_reward": sum(len(set(group)) == 1 for group in totals),
        "groups_with_equal_success": sum(won in (0, size) for won in wins),
        "groups_fully_truncated": sum(all(r.truncated for r in group) for group in groups),
    }


def review(
    rollouts: Sequence[Rollout], data: PromptSet, step: int, count: int, seed: int
) -> dict[str, Any]:
    """Random completions for a person to read, and every failure that was still paid well."""
    chosen = sorted(
        make_rng(seed, "review", str(step)).sample(
            range(len(rollouts)), k=min(count, len(rollouts))
        )
    )
    paid = [i for i, r in enumerate(rollouts) if r.score.total > 0 and not r.score.success]
    paid.sort(key=lambda i: -rollouts[i].score.total)

    def entry(index: int) -> dict[str, Any]:
        found = rollouts[index]
        row = data.rows[found.prompt_id]
        return {
            "prompt_id": found.prompt_id,
            "slot": found.slot,
            "task_id": row.task.task_id,
            "kind": row.kind,
            "prompt": show_prompt(row.prefix),
            "completion": found.text,
            **found.score.as_dict(),
        }

    return {
        "step": step,
        "seed": seed,
        "sampled": [entry(i) for i in chosen],
        "paid_failures": [entry(i) for i in paid[:count]],
    }


# The trainer


class _Reviews(TrainerCallback):
    def __init__(self, run: Run) -> None:
        self.run = run
        self.trainer: Any = None

    def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        """Without a signal, leave the weights alone. AdamW would still apply decay and momentum."""
        if self.trainer.silent:
            kwargs["optimizer"].zero_grad(set_to_none=True)

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        config = self.run.config
        assert isinstance(config, GrpoConfig)
        if state.global_step % config.review_every == 0:
            trainer = self.trainer
            found = review(
                trainer.rollouts, trainer.data, state.global_step, config.review_rows, config.seed
            )
            text = json.dumps(found, indent=1, ensure_ascii=False)
            name = f"review-{state.global_step:06d}.json"
            (self.run.output / name).write_text(text + "\n", "utf-8")
            _publish_review(found)


def _publish_review(found: Mapping[str, Any]) -> None:
    if not os.environ.get("WANDB_API_KEY"):
        return
    import wandb

    if wandb.run is None:
        return
    columns = ["prompt_id", "slot", "kind", "prompt", "completion", "total", "codes"]
    for name in ("sampled", "paid_failures"):
        rows = [[str(row[column]) for column in columns] for row in found[name]]
        table = wandb.Table(columns=columns, data=rows)
        wandb.log({f"review/{name}": table}, step=found["step"])


def _describe(run: Run, logs: Mapping[str, Any], step: int) -> dict[str, Any]:
    (found,) = run.window
    return dict(found)


def _arguments(config: GrpoConfig, output: Path, kind: str) -> Any:
    from trl import GRPOConfig

    return GRPOConfig(
        **common_arguments(config, output, kind),
        # One microbatch per group, and one generation per update.
        per_device_train_batch_size=config.completions,
        gradient_accumulation_steps=config.prompts_per_update,
        steps_per_generation=config.prompts_per_update,
        num_iterations=1,
        num_generations=config.completions,
        max_completion_length=config.completion_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
        # Constant after the warmup. A falling rate would make step 600 look like a plateau.
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=config.warmup_updates,
        loss_type="dapo",
        scale_rewards="group",
        epsilon=config.epsilon,
        epsilon_high=config.epsilon_high,
        beta=config.beta,
        mask_truncated_completions=True,
        use_vllm=False,
        shuffle_dataset=False,
        generation_kwargs={"use_cache": True},
    )


def make_trainer(
    model: Any, config: GrpoConfig, data: PromptSet, run: Run, kind: str, scorer: Scorer
) -> Any:
    from datasets import Dataset
    from trl import GRPOTrainer

    ends = end_tokens(data.family)
    finished = {*ends, data.family.token_id(data.family.spec.pad)}  # as TRL counts them
    # TRL stops, and tells a finished completion from a cut one, by the model's own list.
    model.generation_config.eos_token_id = ends
    plan = Plan(config.curriculum, list(data.rows), config.seed, config.prompts_per_update)

    class DecisionTrainer(GRPOTrainer):  # type: ignore[misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            if set(self.eos_token_ids) != set(ends):
                raise ConfigError(f"the trainer stops at {self.eos_token_ids}, not at {ends}")
            self.data, self.plan = data, plan
            self.rollouts: list[Rollout] = []
            self.silent = False

        # Prompts are already tokens. TRL would render them with a template of its own.
        def _tokenize_prompts(self, prompts: Sequence[str]) -> Any:
            return [data.tokens[name] for name in prompts], None, {}

        def _generate_single_turn(self, prompts: Any, *args: Any, **kwargs: Any) -> Any:
            """In parts, because all sequences of an update at once need too much memory.

            A screening takes hundreds of parts, far more time than a job gets for its last
            checkpoint. No weight has changed since the last update, so stopping here loses nothing.
            """
            size, found = config.generation_batch, []
            for start in range(0, len(prompts), size):
                if run.stop.requested:
                    raise StoppedInsideUpdateError(f"{start} of {len(prompts)} are generated")
                part, _, _ = super()._generate_single_turn(
                    prompts[start : start + size], *args, **kwargs
                )
                found += part
            return found, None, None

        def sample(self, names: Sequence[str], purpose: str, update: int) -> list[Rollout]:
            """Completions that depend only on the weights, the prompts and the update's number."""
            torch.manual_seed(derive_seed(config.seed, purpose, str(update)) % 2**63)
            completions, _, _ = self._generate_single_turn(
                [data.tokens[name] for name in names], None, {}, 1
            )
            return self._score(names, completions)

        def _score(self, names: Sequence[str], completions: Sequence[list[int]]) -> list[Rollout]:
            slots: dict[str, int] = {}
            found = []
            for name, tokens in zip(names, completions, strict=True):
                slot = slots[name] = slots.get(name, -1) + 1
                truncated = tokens[-1] not in finished
                text = data.family.tokenizer.decode(tokens, skip_special_tokens=False)
                score = scorer(data.rows[name], text, truncated)
                found.append(Rollout(name, slot, tokens, text, truncated, score))
            return found

        def _screen(self, update: int) -> None:
            """Open the next epoch with the policy as it is now."""
            candidates = plan.candidates()
            attempts = config.curriculum.attempts
            names = [name for name in candidates for _ in range(attempts)]
            training = self.model.training
            tried = self.sample(names, "screen", update)
            self.model.train(training)
            wins = {name: 0 for name in candidates}
            for rollout in regroup(tried, candidates, attempts):
                wins[rollout.prompt_id] += rollout.score.success
            spread = distribution(wins, attempts)
            # A fresh sample of all prompts, so its mean can be compared between epochs. Success on
            # the admitted prompts cannot: solved ones leave and harder ones stay.
            share = sum(wins.values()) / (attempts * len(wins))
            row = {"update": update, "screened": len(wins), "successes": spread}
            run.append("curriculum.jsonl", row | {"pool_success": share})  # also when none is mixed
            epoch = plan.admit(update, wins)
            row = {"update": update, "admitted": len(epoch.admitted), "until": epoch.end}
            run.append("curriculum.jsonl", row)

        def _generate_and_score_completions(self, inputs: list[dict[str, Any]]) -> dict[str, Any]:
            update = self.state.global_step
            slots = sorted({row["group"] for row in inputs})
            first = update * config.prompts_per_update
            if slots != list(range(first, first + config.prompts_per_update)):
                raise TrainingHaltedError(f"update {update} was handed the groups {slots}")
            if not plan.covers(update):
                self._screen(update)
            chosen = plan.epochs[-1].prompts(update)
            names = [name for name in chosen for _ in range(config.completions)]
            torch.manual_seed(derive_seed(config.seed, "rollout", str(update)) % 2**63)
            output = super()._generate_and_score_completions([{"prompt": name} for name in names])
            if regroup(self.rollouts, chosen, config.completions) != self.rollouts:
                raise TrainingHaltedError("the completions are not in the order of their groups")
            output["advantages"] = advantages_of(self.rollouts, config.completions).to(
                output["advantages"]
            )
            expected = sum(0 if r.truncated else len(r.tokens) for r in self.rollouts)
            counted = int(output["num_items_in_batch"])
            if counted != expected:
                raise TrainingHaltedError(f"{counted} tokens are counted, {expected} should be")
            self.silent = counted == 0 or not bool(output["advantages"].any())
            run.window.append(
                {
                    "input_ids": chosen,
                    "generation_seed": derive_seed(config.seed, "rollout", str(update)) % 2**63,
                    "policy_step": update,
                    "epoch": plan.epochs[-1].number,
                    "counted_tokens": counted,
                    "skipped": self.silent,
                    **summarize_update(self.rollouts, config.completions),
                }
            )
            for rollout, advantage in zip(
                self.rollouts, output["advantages"].tolist(), strict=True
            ):
                run.append(
                    "rollouts.jsonl",
                    {
                        "update": update + 1,
                        "prompt_id": rollout.prompt_id,
                        "slot": rollout.slot,
                        "tokens": len(rollout.tokens),
                        "truncated": rollout.truncated,
                        "advantage": advantage,
                        **rollout.score.as_dict(),
                    },
                )
            return output

        def compute_loss(self, model: Any, inputs: Any, *args: Any, **kwargs: Any) -> Any:
            prompts, completions = inputs["prompt_ids"], inputs["completion_ids"]
            mask = inputs["completion_mask"]
            ids = torch.cat([prompts, completions], dim=1)
            attention = torch.cat([inputs["prompt_mask"], mask], dim=1)
            labels = ids.masked_fill(attention == 0, IGNORE)
            labels[:, : prompts.shape[1]] = IGNORE
            output = model(
                input_ids=ids,
                attention_mask=attention,
                labels=labels,
                use_cache=False,
                fused_lm_head=True,
            )
            log_probs = output.log_probs[:, -completions.shape[1] :]
            # The batch is used once, so the policy that sampled it is the one being updated.
            return grpo_step_loss(
                log_probs,
                log_probs.detach(),
                inputs["advantages"],
                mask,
                int(inputs["num_items_in_batch"]),
                config,
            )

        def _save_checkpoint(self, *args: Any, **kwargs: Any) -> None:
            super()._save_checkpoint(*args, **kwargs)
            target = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
            (target / CURRICULUM).write_text(json.dumps(plan.dump(), sort_keys=True), "utf-8")

    def reward(prompts: Sequence[str], completion_ids: Any, **kwargs: Any) -> list[float]:
        trainer.rollouts = trainer._score(prompts, completion_ids)
        return [rollout.score.total for rollout in trainer.rollouts]

    if run.restored is not None:
        saved = json.loads((run.restored.directory / CURRICULUM).read_text("utf-8"))
        plan.restore(saved)
    reviews = _Reviews(run)
    total = config.updates * config.prompts_per_update
    trainer = DecisionTrainer(
        model=model,
        reward_funcs=reward,
        args=_arguments(config, run.output, kind),
        # Only numbers of groups. Which prompt a group gets is decided when its epoch opens.
        train_dataset=Dataset.from_dict({"prompt": [""] * total, "group": list(range(total))}),
        processing_class=wrap_tokenizer(data.family),
        callbacks=[reviews, Monitor(run, _describe), run.saver],
    )
    reviews.trainer = trainer
    return trainer


def run_grpo(
    config: GrpoConfig,
    data: PromptSet,
    store: CheckpointStore,
    *,
    loader: Loader,
    attempt_id: str,
    output_dir: Path,
    resume: bool,
    stop_after: int | None = None,
    stop: StopFlag | None = None,
    callbacks: Sequence[Any] = (),
    scorer: Scorer | None = None,
) -> int:
    """`loader` returns the base with the parent adapter in place, see `parents.continued`."""
    identity = config.identity(data.ids_sha256, data.family.digests)
    identity["reward"] = reward_identity(config.reward)

    def start(run: Run) -> Any:
        model, matches = loader(config)
        report = inventory(model, matches, config)
        (output_dir / "inventory.json").write_text(json.dumps(report, indent=1) + "\n", "utf-8")
        return make_trainer(
            model, config, data, run, precision(), scorer or sandbox_scorer(config, data.family)
        )

    return execute(
        config,
        start,
        store,
        data_sha256=data.ids_sha256,
        identity=identity,
        dataset_rows=config.updates * config.effective_batch,
        attempt_id=attempt_id,
        output_dir=output_dir,
        resume=resume,
        stop_after=stop_after,
        stop=stop,
        callbacks=callbacks,
    )
