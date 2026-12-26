"""Business state, its snapshots and the private event log."""

import copy
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from .clock import FakeClock
from .hashing import stable_hash

ABSENT = "<absent>"


class Backend(Protocol):
    def reset(self, seed: int) -> None: ...

    def snapshot(self) -> dict[str, Any]: ...


def flatten(value: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Logical paths such as services.svc-checkout.current_version. Lists are leaves."""
    flat: dict[str, Any] = {}
    for key, item in value.items():
        path = f"{prefix}{key}"
        if isinstance(item, Mapping) and item:
            flat.update(flatten(item, f"{path}."))
        else:
            flat[path] = item
    return flat


def changes(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, list[Any]]:
    """{path: [old, new]} for every leaf that differs. Creating an entity lists its leaves."""
    old, new = flatten(before), flatten(after)
    # An empty container that gained its first entry is not a change of its own.
    for tree, other in ((old, new), (new, old)):
        for path in [p for p, v in tree.items() if v == {}]:
            if any(q.startswith(f"{path}.") for q in other):
                del tree[path]
    return {
        path: [old.get(path, ABSENT), new.get(path, ABSENT)]
        for path in sorted(old.keys() | new.keys())
        if old.get(path, ABSENT) != new.get(path, ABSENT)
    }


@dataclass(frozen=True)
class Event:
    """One attempted call. The model never sees this."""

    turn: int
    call_id: str
    tool: str
    arguments: dict[str, Any]
    outcome: str  # "ok" or an error code
    before_hash: str
    after_hash: str
    changes: dict[str, list[Any]]


@dataclass
class World:
    """What a tool may touch. Tools edit state in place on a private copy."""

    state: dict[str, Any]
    clock: FakeClock
    counters: dict[str, int]

    def next_id(self, prefix: str) -> str:
        self.counters[prefix] = self.counters.get(prefix, 0) + 1
        return f"{prefix}-{self.counters[prefix]}"

    def timestamp(self) -> str:
        return self.clock.now().strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class StateBackend:
    """A seeded in-memory state machine. Reset rebuilds data, clock, counters and history."""

    domain: str
    build: Callable[[int], str]  # seed -> canonical JSON of the initial state
    seed: int
    world: World = field(init=False)
    events: list[Event] = field(init=False)
    violations: list[str] = field(init=False)
    exposed: frozenset[str] | None = field(init=False)
    turn: int = field(init=False)
    _text: str = field(init=False, repr=False)  # canonical JSON of world.state
    _digest: str | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.reset(self.seed)

    def reset(self, seed: int) -> None:
        self.seed = seed
        text = self.build(seed)
        self.commit(World(json.loads(text), FakeClock(), {}), text)
        self.events = []
        self.violations = []
        self.exposed = None
        self.turn = 0

    def expose(self, names: list[str]) -> None:
        self.exposed = frozenset(names)

    def initial_state(self) -> dict[str, Any]:
        return json.loads(self.build(self.seed))

    def commit(self, world: World, text: str) -> None:
        """Replace the world. This is the only way it changes, so text and digest stay valid."""
        self.world = world
        self._text = text
        self._digest = None

    def scratch(self) -> tuple[World, str]:
        """A private copy for one call, with the text it was made from."""
        clock = FakeClock(self.world.clock.now())
        world = World(json.loads(self._text), clock, copy.copy(self.world.counters))
        return world, self._text

    def digest(self) -> str:
        if self._digest is None:
            self._digest = snapshot_hash(self)
        return self._digest

    def snapshot(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "seed": self.seed,
            "now": self.world.timestamp(),
            "counters": dict(self.world.counters),
            "state": json.loads(self._text),
        }


class EmptyBackend:
    """Holds no domain entities. Its snapshot depends on the seed and nothing else."""

    def __init__(self, seed: int = 0) -> None:
        self.reset(seed)

    def reset(self, seed: int) -> None:
        from .rng import derive_seed

        self._seed = seed
        self._stream = derive_seed(seed, "backend", "empty")

    def snapshot(self) -> dict[str, Any]:
        return {"entities": {}, "seed": self._seed, "stream": self._stream}


def snapshot_hash(backend: Backend) -> str:
    return stable_hash(backend.snapshot())
