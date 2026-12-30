"""Domains, task templates and the policies derived from them.

A template reads a seeded world and returns a Case: the request, the golden plan, the allowed writes
and the rules for the answer. Everything else is derived. In particular each check gets a
wrong policy that breaks it, so no check can exist without a counterexample.
"""

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from random import Random
from typing import Any, Literal

from .answers import Answers, AsksFor, Ordered, Rule, Says, render
from .errors import CONTRACT_ERRORS, InternalToolError, ToolError, UnusableSeedError
from .hashing import canonical_json
from .records import CallPolicy, Message, Split, Task, ToolCall, ToolSpec, Verdict
from .rng import make_rng
from .splits import HELDOUT_DOMAIN, RANGES, require_split, split_of
from .state import Event, StateBackend, changes
from .tool import ToolRegistry

Kind = Literal["single", "multi", "parallel", "direct", "clarify", "recover", "distract"]
CALL_POLICY: dict[str, CallPolicy] = {"direct": "no_call", "clarify": "clarify"}
MAX_STEPS = 12
EXPOSED_TOOLS = 7


@dataclass(frozen=True)
class Call:
    """A scripted call. The tool name is given without its domain."""

    tool: str
    args: dict[str, Any]


def call(tool: str, /, **args: Any) -> Call:
    return Call(tool, args)


Turn = list[Call] | str


@dataclass(frozen=True)
class Near:
    """A plausible wrong policy written by hand for one check."""

    name: str
    check: str
    plan: list[list[Call]]
    reply: str | None = None  # defaults to the golden reply


@dataclass(frozen=True)
class Case:
    ask: Sequence[str]
    rules: dict[str, Rule]
    reply: str
    # Wording for dev and test. Training never sees it, so in-domain scores also measure
    # paraphrasing, and the 13-word overlap filter cannot empty a training template.
    ask_eval: str = ""
    plan: list[list[Call]] = field(default_factory=list)
    writes: dict[str, Any] = field(default_factory=dict)
    optional: tuple[str, ...] = ()
    near: tuple[Near, ...] = ()
    distractors: tuple[str, ...] = ()  # tools that must be on offer for the trap to exist


class Facts:
    """A template's read-only view of the world, with its own random stream."""

    def __init__(self, state: dict[str, Any], rng: Random) -> None:
        self.state = state
        self.rng = rng

    def table(self, name: str) -> dict[str, Any]:
        return self.state[name]

    def pick(self, name: str, where: Callable[[dict[str, Any]], bool] = lambda row: True) -> str:
        """The key of one matching row."""
        return self.sample(name, 1, where)[0]

    def sample(
        self, name: str, count: int, where: Callable[[dict[str, Any]], bool] = lambda row: True
    ) -> list[str]:
        keys = [key for key, row in sorted(self.state[name].items()) if where(row)]
        if len(keys) < count:
            raise InternalToolError(f"the world has {len(keys)} matching {name}, need {count}")
        return self.rng.sample(keys, count)

    def choice(self, items: Iterable[Any]) -> Any:
        return self.rng.choice(sorted(items))


@dataclass(frozen=True)
class Template:
    name: str
    kind: Kind
    build: Callable[[Facts], Case]


@dataclass(frozen=True)
class WrongPolicy:
    name: str
    check: str
    turns: tuple[Turn, ...]


@dataclass(frozen=True)
class Compiled:
    case: Case
    instruction: str
    golden: tuple[Turn, ...]
    wrong: tuple[WrongPolicy, ...]
    tool_names: tuple[str, ...]
    optimal_steps: int
    tags: tuple[str, ...]


SYSTEM_PROMPT = """You operate {title}. Use the tools to do what the user asks.
- Change only what the request calls for.
- If the request leaves out a detail that only the user can decide, call no tools and ask one \
question that names the missing detail.
- If the request already contains every fact you need, call no tools and answer directly.
- When the user asks for an answer line, finish with a line "Answer: <value>"."""


class SandboxDomain:
    def __init__(
        self,
        name: str,
        title: str,
        registry: ToolRegistry,
        world: Callable[[int], dict[str, Any]],
        peek: Callable[[dict[str, Any]], Call],
        intrusions: Callable[[dict[str, Any]], list[Call]],
    ) -> None:
        self.name = name
        self.system_prompt = SYSTEM_PROMPT.format(title=title)
        self.registry = registry
        self.templates: dict[str, Template] = {}
        self._peek = peek
        self._intrusions = intrusions
        # Worlds are immutable JSON text, so sharing them between episodes cannot leak state.
        self._world = lru_cache(maxsize=512)(lambda seed: canonical_json(world(seed)))
        self._compiled = lru_cache(maxsize=2048)(self._compile)

    def template(self, kind: Kind) -> Callable[[Callable[[Facts], Case]], Callable[[Facts], Case]]:
        def register(build: Callable[[Facts], Case]) -> Callable[[Facts], Case]:
            if build.__name__ in self.templates:
                raise ValueError(f"template {self.name}/{build.__name__} is registered twice")
            self.templates[build.__name__] = Template(build.__name__, kind, build)
            return build

        return register

    def forget(self) -> None:
        """Drop cached worlds and compiled tasks."""
        self._world.cache_clear()
        self._compiled.cache_clear()

    # Source protocol

    def tools(self) -> list[ToolSpec]:
        return self.registry.specs()

    def make_backend(self, seed: int) -> StateBackend:
        return StateBackend(self.name, self._world, seed)

    def execute(self, backend: StateBackend, request: ToolCall) -> str:
        """Run one call atomically. Bad calls return error JSON and change nothing."""
        before = backend.digest()
        world, old_text = backend.scratch()
        difference: dict[str, list[Any]] = {}
        try:
            tool = self.registry.get(request.name)
            if tool is None:
                raise ToolError("unknown_tool", tool=request.name)
            if backend.exposed is not None and request.name not in backend.exposed:
                raise ToolError("disallowed_tool", tool=request.name)
            result = tool.run(world, tool.parse(request.arguments))
            output, outcome = canonical_json(result), "ok"
        except ToolError as error:
            output, outcome = canonical_json(error.payload()), error.code
        except Exception as error:
            raise InternalToolError(f"{request.name} failed: {error!r}") from error
        else:
            text = canonical_json(world.state)
            difference = changes(backend.world.state, world.state) if text != old_text else {}
            if difference and not tool.spec.mutates:
                raise InternalToolError(f"{request.name} is declared read-only but wrote state")
            if difference:
                world.clock.advance(60)
                backend.commit(world, text)
        backend.events.append(
            Event(
                turn=backend.turn,
                call_id=request.id,
                tool=request.name,
                arguments=_storable(request.arguments),
                outcome=outcome,
                before_hash=before,
                after_hash=backend.digest(),
                changes=difference,
            )
        )
        return output

    def verify(self, task: Task, backend: StateBackend, messages: list[Message]) -> Verdict:
        from .verifier import verify_case

        return verify_case(task, self.compiled(task.template, task.seed).case, backend, messages)

    def sample_tasks(self, rng: Random, n: int, split: Split) -> list[Task]:
        """Distinct tasks, spread evenly over the templates."""
        names = sorted(self.templates)
        rng.shuffle(names)
        seeds = RANGES[split]
        tasks: dict[str, Task] = {}
        while len(tasks) < n:
            seed = rng.randrange(seeds.start, seeds.stop)
            task = self.task(names[len(tasks) % len(names)], seed, split)
            tasks.setdefault(task.task_id, task)
        return list(tasks.values())

    # Compilation

    def task(self, template: str, seed: int, split: Split) -> Task:
        require_split(self.name, split, seed)
        compiled = self.compiled(template, seed)
        return Task(
            task_id=f"{self.name}/{template}/{seed}",
            domain=self.name,
            template=template,
            split=split,
            instruction=compiled.instruction,
            seed=seed,
            call_policy=CALL_POLICY.get(self.templates[template].kind, "must_call"),
            tool_names=list(compiled.tool_names),
            optimal_steps=compiled.optimal_steps,
            max_steps=MAX_STEPS,
            tags=list(compiled.tags),
        )

    def compiled(self, template: str, seed: int) -> Compiled:
        return self._compiled(template, seed)

    def qualified(self, name: str) -> str:
        return f"{self.name}.{name}"

    def play(self, backend: StateBackend, plan: Iterable[list[Call]]) -> list[Event]:
        """Execute scripted calls directly and return their events."""
        start = len(backend.events)
        for turn in plan:
            backend.turn += 1
            for index, item in enumerate(turn):
                identifier = f"call_{backend.turn}_{index}"
                name = self.qualified(item.tool)
                self.execute(backend, ToolCall(id=identifier, name=name, arguments=item.args))
        return backend.events[start:]

    def _compile(self, name: str, seed: int) -> Compiled:
        template = self.templates[name]
        state = json.loads(self._world(seed))
        case = template.build(Facts(state, make_rng(seed, "facts", self.name, name)))
        self._check_case(template, case)
        self._check_work_remains(template, case, state)
        backend = self.make_backend(seed)
        events = self.play(backend, case.plan)
        broken = [e for e in events if e.outcome in CONTRACT_ERRORS]
        if broken:
            raise InternalToolError(f"{self.name}/{name}/{seed}: golden call is invalid: {broken}")
        reply = render(case.reply, case.rules)
        peek = self._peek(state)
        wrong = self._wrong_policies(template, case, backend, reply, peek)
        needed = {c.tool for turn in case.plan for c in turn} | {peek.tool} | set(case.distractors)
        needed |= {c.tool for p in wrong for t in p.turns if not isinstance(t, str) for c in t}
        names = {self.qualified(tool) for tool in needed}
        missing = sorted(n for n in names if self.registry.get(n) is None)
        if missing:
            raise InternalToolError(f"{self.name}/{name} refers to missing tools {missing}")
        others = [spec.name for spec in self.registry.specs() if spec.name not in names]
        rng = make_rng(seed, "tools", self.name, name)
        extra = rng.sample(others, min(len(others), max(0, EXPOSED_TOOLS - len(names))))
        text = make_rng(seed, "text", self.name, name)
        tags = {
            "parallel": any(len(turn) > 1 for turn in case.plan),
            "multi_step": len(events) >= 3,
            "error_recovery": any(event.outcome != "ok" for event in events),
            "distractor": template.kind == "distract",
        }
        return Compiled(
            case=case,
            instruction=self._wording(case, name, seed, text),
            golden=(*case.plan, reply),
            wrong=wrong,
            tool_names=tuple(sorted(names | set(extra))),
            optimal_steps=len(case.plan) + 1,
            tags=tuple(sorted(tag for tag, present in tags.items() if present)),
        )

    def _wording(self, case: Case, name: str, seed: int, text: Random) -> str:
        if self.name == HELDOUT_DOMAIN:
            return text.choice(list(case.ask))
        if not case.ask_eval or case.ask_eval in case.ask:
            raise InternalToolError(f"{self.name}/{name} has no separate evaluation wording")
        return case.ask_eval if split_of(seed) in ("dev", "test") else text.choice(list(case.ask))

    def _check_case(self, template: Template, case: Case) -> None:
        label = f"{self.name}/{template.name}"
        quiet = template.kind in CALL_POLICY
        if quiet == bool(case.plan):
            raise InternalToolError(f"{label}: a {template.kind} template has the wrong plan shape")
        if not case.rules:
            raise InternalToolError(f"{label}: the answer is not checked")
        if (template.kind == "clarify") != any(isinstance(r, AsksFor) for r in case.rules.values()):
            raise InternalToolError(f"{label}: only clarify templates ask for a detail")
        for key, rule in case.rules.items():
            if isinstance(rule, Says | Answers | Ordered) and rule.value == rule.wrong:
                raise UnusableSeedError(f"{label}: rule {key} has no near miss")

    def _check_work_remains(self, template: Template, case: Case, state: dict[str, Any]) -> None:
        """Refuse a task that is already solved, or whose target does not differ from the start."""
        from .verifier import reached_target

        for path, target in case.writes.items():
            if reached_target(Case(ask=(), rules={}, reply="", writes={path: target}), state):
                raise InternalToolError(f"{self.name}/{template.name}: {path} is already done")

    def _wrong_policies(
        self, template: Template, case: Case, solved: StateBackend, reply: str, peek: Call
    ) -> tuple[WrongPolicy, ...]:
        plan = list(case.plan)
        found = [WrongPolicy("never_answers", "finished", (*plan, ""))]
        for key, rule in case.rules.items():
            text = render(case.reply, case.rules, wrong=key)
            if isinstance(rule, AsksFor):
                text = "Could you give me more details?"
            found.append(WrongPolicy(f"wrong_{key}", rule.check_name(key), (*plan, text)))
        if template.kind in CALL_POLICY:
            found.append(WrongPolicy("calls_a_tool", "no_tool_calls", ([peek], reply)))
        else:
            found.append(WrongPolicy("skips_the_tools", "called_tool", (reply,)))
            intruder = self._intruder(case, solved)
            found.append(
                WrongPolicy(
                    "touches_something_else", "no_forbidden_writes", (*plan, [intruder], reply)
                )
            )
        if case.writes:
            reads = [[c for c in turn if not self._mutates(c)] for turn in plan]
            idle = [turn for turn in reads if turn] or [[peek]]
            found.append(WrongPolicy("claims_without_acting", "final_state", (*idle, reply)))
        found += [WrongPolicy(n.name, n.check, (*n.plan, n.reply or reply)) for n in case.near]
        return tuple(found)

    def _mutates(self, item: Call) -> bool:
        tool = self.registry.get(self.qualified(item.tool))
        return tool is not None and tool.spec.mutates

    def _intruder(self, case: Case, solved: StateBackend) -> Call:
        """A valid write that the finished case does not allow."""
        from .verifier import forbidden_changes

        for candidate in self._intrusions(solved.initial_state()):
            trial = StateBackend(self.name, self._world, solved.seed)
            trial.commit(*solved.scratch())
            (event,) = self.play(trial, [[candidate]])
            if event.outcome == "ok" and forbidden_changes(case, [event]):
                return candidate
        raise InternalToolError(f"{self.name}: no unrelated write is available")


def _storable(arguments: dict[str, Any]) -> dict[str, Any]:
    try:
        canonical_json(arguments).encode("utf-8")
    except (ValueError, TypeError, RecursionError):
        return {"<unrepresentable>": repr(arguments)[:200].encode("ascii", "replace").decode()}
    return arguments
