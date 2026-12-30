"""Choose the next tasks from the cells that still need rows."""

from collections import Counter
from random import Random
from typing import Any

from langgraph.types import Overwrite
from temper_sandbox.core.errors import UnusableSeedError
from temper_sandbox.core.hashing import stable_hash
from temper_sandbox.core.records import Message, Task
from temper_sandbox.core.rng import make_rng
from temper_sandbox.core.scripted import to_message
from temper_sandbox.core.splits import RANGES, require_trainable
from temper_sandbox.domains import load_domain

from ..engine import Engine, State
from ..quotas import Population
from ..similarity import calls_hash
from ..store import Key

SEED_TRIES = 60  # per slot, before a template counts as used up
KIND_BEHAVIORS = {"direct": ("no_call",), "clarify": ("clarify",)}
TAG_BEHAVIORS = {
    "parallel": "parallel",
    "multi_step": "three_calls",
    "error_recovery": "error_recovery",
}


def template_behaviors(domain_name: str, template: str) -> tuple[str, ...]:
    """What a template is expected to add. Quotas count observed behavior instead."""
    domain = load_domain(domain_name)
    kind = domain.templates[template].kind
    tags = domain.compiled(template, 0).tags
    return KIND_BEHAVIORS.get(kind) or tuple(TAG_BEHAVIORS[t] for t in tags if t in TAG_BEHAVIORS)


def routed(engine: Engine) -> set[str]:
    """Templates that the primary teacher rarely solves, judged on enough scored attempts."""
    if engine.config.fallback is None:
        return set()
    rule = engine.config.routing
    yields = engine.ledger.yields(engine.config.teacher.model_id)
    return {
        template
        for template, (passed, scored) in yields.items()
        if scored >= rule.after_scored and passed / scored < rule.below
    }


def available(engine: Engine) -> list[str]:
    """Templates that the teacher now being served should work on."""
    names = [f"{d}/{t}" for d in engine.config.domains for t in sorted(load_domain(d).templates)]
    hard = routed(engine)
    return [name for name in names if (name in hard) == (engine.role == "fallback")]


def _expected_rows(engine: Engine, passed: int, scored: int) -> float:
    """The chance that at least one of the samples passes, with a mild prior."""
    rate = (passed + 1) / (scored + 2)
    return 1 - (1 - rate) ** len(engine.config.sample_temperatures)


class Planner:
    """Ranks templates by how scarce the rows are that they can still supply."""

    def __init__(self, engine: Engine, population: Population, rng: Random) -> None:
        self.engine = engine
        self.population = population
        self.names = available(engine)
        self.behaviors = {name: template_behaviors(*name.split("/")) for name in self.names}
        self.tie_break = {name: rng.random() for name in self.names}
        self.held = Counter(population.templates)
        self.held.update(row.template for row in engine.ledger.reserve())
        self.planned: Counter[str] = Counter()
        self.gained: Counter[str] = Counter()
        yields = engine.ledger.yields(engine.teacher.model_id)
        self.expected = {
            name: _expected_rows(engine, *yields.get(name, (0, 0))) for name in self.names
        }

    def room(self, name: str) -> float:
        return self.population.cap - self.held[name] - self.planned[name]

    def next(self, exhausted: set[str]) -> str | None:
        open_names = [n for n in self.names if n not in exhausted and self.room(n) > 0]
        if not open_names:
            return None
        deficits = {
            b: count - self.gained[b]
            for b, count in self.population.deficits().items()
            if count > self.gained[b]
        }
        slots = max(0.0, self.population.open_slots - sum(self.planned.values()))
        useful = open_names
        if deficits and slots <= sum(deficits.values()):
            # Every slot left is reserved, so a row without a missing behavior would be deferred.
            useful = [n for n in open_names if set(self.behaviors[n]) & deficits.keys()]
            useful = useful or open_names
        capacity: Counter[str] = Counter()
        for name in open_names:
            for behavior in self.behaviors[name]:
                capacity[behavior] += self.room(name)
        total = sum(self.room(name) for name in open_names)

        def rank(name: str) -> tuple[float, float, float]:
            shares = [deficits.get(b, 0) / capacity[b] for b in self.behaviors[name]]
            scarcity = max([slots / total, *shares])
            return -scarcity, self.held[name] + self.planned[name], self.tie_break[name]

        choice = min(useful, key=rank)
        self.planned[choice] += self.expected[choice]
        for behavior in self.behaviors[choice]:
            self.gained[behavior] += self.expected[choice]
        return choice


def _fresh(engine: Engine, name: str, rng: Random, chosen: set[str]) -> Task | None:
    """A task that was never proposed, avoids evaluation text and would not repeat a kept row."""
    domain_name, template = name.split("/")
    domain, seeds = load_domain(domain_name), RANGES["train"]
    index = engine.duplicates()
    for _ in range(SEED_TRIES):
        try:
            task = domain.task(template, rng.randrange(seeds.start, seeds.stop), "train")
        except UnusableSeedError:
            continue
        if task.task_id in chosen or engine.ledger.was_proposed(task.task_id):
            continue
        if engine.evaluation.hits([Message(role="user", content=task.instruction)]):
            continue
        # The golden calls predict the teacher's. This saves GPU time and decides nothing.
        golden = domain.compiled(template, task.seed).golden
        if index.find(task.instruction, calls_hash([to_message(domain, t) for t in golden])):
            continue
        return task
    return None


def _listed(engine: Engine) -> list[Task]:
    """The next tasks of a fixed list."""
    found = []
    for task_id in engine.config.tasks or ():
        domain, template, seed = task_id.split("/")
        if not engine.ledger.was_proposed(task_id):
            found.append(load_domain(domain).task(template, int(seed), "train"))
    return found[: engine.config.proposal_batch_size]


def _retries(engine: Engine) -> list[dict[str, Any]]:
    """Attempts that never got an answer, grouped by task."""
    limit = engine.config.infrastructure_retries
    grouped: dict[str, list[Key]] = {}
    for key in engine.ledger.retryable(engine.teacher.model_id, limit):
        grouped.setdefault(key.task_id, []).append(key)
    work = []
    for task_id, keys in sorted(grouped.items())[: engine.config.proposal_batch_size]:
        domain, template, seed = task_id.split("/")
        task = load_domain(domain).task(template, int(seed), "train")
        work.append(_work(task, [key.sample_index for key in keys]))
    return work


def _work(task: Task, samples: list[int]) -> dict[str, Any]:
    require_trainable(task)
    return {"task": task.model_dump(mode="json"), "samples": samples}


def stop_reason(engine: Engine) -> str | None:
    """Why no further batch should start, or None."""
    config, ledger = engine.config, engine.ledger
    if engine.population().complete:
        return "complete"
    usage = ledger.usage()
    if usage["logical_attempts"] >= config.limits.max_attempts:
        return "attempt_limit"
    if usage["tokens_out"] >= config.limits.max_output_tokens:
        return "token_limit"
    gains = ledger.recent_gains(config.limits.stale_batches)
    if len(gains) == config.limits.stale_batches and not any(gains):
        return "no_progress"
    return None


def draw(engine: Engine, sequence: int) -> dict[str, Any]:
    """The proposal for a batch. It depends on the ledger, the seed and the sequence only."""
    config = engine.config
    rng = make_rng(config.seed, "proposal", engine.ledger.digest, str(sequence))
    before = stable_hash(repr(rng.getstate()))
    samples = list(range(len(config.sample_temperatures)))
    work = _retries(engine)
    if config.tasks is not None:
        work = work or [_work(task, samples) for task in _listed(engine)]
    elif len(work) < config.proposal_batch_size:
        planner = Planner(engine, engine.population(), rng)
        chosen: set[str] = set()
        exhausted: set[str] = set()
        while len(work) < config.proposal_batch_size:
            name = planner.next(exhausted)
            if name is None:
                break
            task = _fresh(engine, name, rng, chosen)
            if task is None:
                exhausted.add(name)
                continue
            chosen.add(task.task_id)
            work.append(_work(task, samples))
    return {
        "batch_id": stable_hash([engine.ledger.digest, sequence])[:16],
        "sequence": sequence,
        "teacher": engine.role,
        "rng_before": before,
        "rng_after": stable_hash(repr(rng.getstate())),
        "work": work,
    }


def _exhausted(engine: Engine) -> str:
    if engine.config.tasks is not None:
        return "tasks_exhausted"
    if engine.role == "primary" and routed(engine):
        return "needs_fallback_teacher"
    if engine.role == "fallback":
        return "needs_primary_teacher"
    return "seeds_exhausted"


async def propose_tasks(engine: Engine, state: State) -> State:
    ledger = engine.ledger
    sequence = ledger.commits() + 1
    proposal = ledger.proposal(sequence)
    empty = {"rollouts": Overwrite([]), "kept": Overwrite([]), "stats": Overwrite({})}
    empty |= {"decisions": {}, "audits": []}
    if proposal is None:
        reason = stop_reason(engine)
        if reason is None:
            proposal = draw(engine, sequence)
            reason = None if proposal["work"] else _exhausted(engine)
        if reason is not None:
            return {**empty, "batch_id": "", "sequence": sequence, "tasks": [], "stop": reason}
        ledger.save_proposal(proposal)
        engine.hook("proposal_committed")
    elif proposal["teacher"] != engine.role:
        raise ValueError(f"batch {sequence} is waiting for the {proposal['teacher']} teacher")
    return {
        **empty,
        "batch_id": proposal["batch_id"],
        "sequence": sequence,
        "tasks": proposal["work"],
        "stop": None,
    }
