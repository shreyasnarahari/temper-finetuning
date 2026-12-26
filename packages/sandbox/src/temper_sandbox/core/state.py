"""Backend contract and the empty backend used to prove determinism in M0."""

from typing import Any, Protocol

from .hashing import stable_hash
from .rng import derive_seed


class Backend(Protocol):
    def reset(self, seed: int) -> None: ...

    def snapshot(self) -> dict[str, Any]: ...


class EmptyBackend:
    """Holds no domain entities. Its snapshot depends on the seed and nothing else."""

    def __init__(self, seed: int = 0) -> None:
        self.reset(seed)

    def reset(self, seed: int) -> None:
        self._seed = seed
        self._stream = derive_seed(seed, "backend", "empty")

    def snapshot(self) -> dict[str, Any]:
        return {"entities": {}, "seed": self._seed, "stream": self._stream}


def snapshot_hash(backend: Backend) -> str:
    return stable_hash(backend.snapshot())
