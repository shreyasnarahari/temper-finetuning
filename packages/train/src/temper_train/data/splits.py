"""The training side of the split rules. The rules themselves live in the sandbox."""

from collections.abc import Iterable, Iterator

from temper_sandbox.core.records import Task
from temper_sandbox.core.splits import (
    ALGORITHM,
    RANGES,
    SplitError,
    require_split,
    require_trainable,
    split_of,
)

__all__ = ["ALGORITHM", "RANGES", "SplitError", "require_split", "split_of", "trainable"]


def trainable(tasks: Iterable[Task]) -> Iterator[Task]:
    """Pass training tasks through and stop at the first one that is not."""
    for task in tasks:
        require_trainable(task)
        yield task
