"""A toy E4B, short prompts and a reward that random weights can earn. For the trainer tests."""

import torch
from stepkit import prompt_after
from temper_train.config import GrpoConfig
from temper_train.grpo import PromptSet
from temper_train.models import attach
from temper_train.parents import continued
from temper_train.rewards import PARTS, StepScore
from tinymodels import tiny

NAME = "gemma-4-e4b"
PROMPTS = 12


def config(**changes):
    values = {
        "run": "toy-grpo",
        "family": NAME,
        "loader": "transformers",
        "base": {"repository": "toy/e4b", "revision": "a" * 40, "storage": "bf16"},
        "adapter": {"rank": 2, "alpha": 4},
        "optimizer": {"name": "adamw_torch", "learning_rate": 0.02},
        "context": 64,
        "parent": {"run": "toy-sft", "step": 1, "revision": "b" * 40, "adapter_sha256": "c" * 64},
        "data": {"path": "p"},
        "prompt_tokens": 32,
        "completion_tokens": 6,
        "completions": 4,
        "prompts_per_update": 2,
        "generation_batch": 4,
        "curriculum": {"attempts": 4, "lowest": 1, "highest": 3, "screen": 6, "passes": 1},
        "total_updates": 6,
        "warmup_updates": 0,
        "milestone_updates": [2, 4],
        "save_every": 1,
        "review_every": 2,
        "review_rows": 3,
    }
    return GrpoConfig.model_validate({**values, **changes})


def prompt_set(family):
    base = prompt_after("triage/read_owner")
    rows, tokens = {}, {}
    for number in range(PROMPTS):
        name = f"prompt-{number:02d}"
        rows[name] = base.model_copy(update={"prompt_id": name})
        text = "q" * (1 + number % 5) + chr(97 + number)
        tokens[name] = family.tokenizer.encode(text, add_special_tokens=False).ids
    return PromptSet(rows, tokens, "f" * 64, family)


def scored(success, form=False):
    parts = dict.fromkeys(PARTS, 0.0) | {"success": float(success), "format": 0.2 * form}
    names = ("call_turn", "no_call_violation", "clarify_violation")
    return StepScore(parts, {"success": success, **dict.fromkeys(names, False)}, 0, 1, ())


def first_letter(row, text, truncated):
    """Success for a text that starts in the lower half of the byte alphabet."""
    return scored(ord(text[0]) % 2 == 0 if text else False, len(text) % 2 == 0)


def parent_adapter(directory, family):
    model, _ = fresh(family)(config())
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".lora_B." in name:
                parameter.copy_(0.05 * torch.randn(parameter.shape, generator=generator))
    model.save_pretrained(directory)
    return directory


def fresh(family, ends=True):
    """Random weights almost never end a turn, and a completion that is cut off counts for nothing.
    With `ends`, every token has a fair chance to be the last one."""

    def load(settings):
        model = tiny(NAME, family.tokenizer.get_vocab_size())
        if ends:
            ids = torch.arange(40, 72).view(4, 8)
            with torch.no_grad():
                hidden = model.model(input_ids=ids).last_hidden_state.flatten(0, 1).mean(dim=0)
                row = 4.5 * hidden / hidden.square().sum()
                model.get_output_embeddings().weight[family.token_id("<turn|>")] = row
        return attach(model, settings)

    return load


def loader(family, parent, ends=True):
    return continued(parent, fresh(family, ends))
