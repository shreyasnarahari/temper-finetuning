"""Which seeds belong to which split. Shared by the sandbox, engine, training and evaluation."""

from .hashing import stable_hash
from .records import Split, Task

ALGORITHM = "temper-split-v1"
HELDOUT_DOMAIN = "pr_review"
CANDIDATES = 200  # seeds considered per template, taken from the start of the split's range

RANGES: dict[Split, range] = {
    "train": range(0, 1_000_000),
    "dev": range(1_000_000, 1_100_000),
    "test": range(1_100_000, 1_200_000),
    "heldout": range(1_200_000, 1_300_000),
    "pilot": range(1_300_000, 1_400_000),
}


class SplitError(ValueError):
    """A task sits in a split that its domain or seed does not allow."""


def split_of(seed: int) -> Split:
    for split, seeds in RANGES.items():
        if seed in seeds:
            return split
    raise SplitError(f"seed {seed} is outside every reserved range")


def require_split(domain: str, split: Split, seed: int) -> None:
    actual = split_of(seed)
    if actual != split:
        raise SplitError(f"seed {seed} belongs to {actual}, not {split}")
    if split == "pilot":
        return
    if (domain == HELDOUT_DOMAIN) != (split == "heldout"):
        raise SplitError(f"{domain} may not appear in {split}")


def require_trainable(task: Task) -> None:
    """The gate for anything that may reach a training file."""
    require_split(task.domain, task.split, task.seed)
    if task.split != "train":
        raise SplitError(f"{task.task_id} is in {task.split} and cannot be trained on")


def candidate_seeds(domain: str, template: str, split: Split) -> list[int]:
    """Seeds in selection order. Changing any input here requires a new suite ID."""
    start = RANGES[split].start
    pool = range(start, start + CANDIDATES)
    return sorted(pool, key=lambda seed: stable_hash([ALGORITHM, domain, template, seed]))
