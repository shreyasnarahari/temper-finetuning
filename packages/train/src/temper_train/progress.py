"""Does one assistant turn move a sandbox task forward? Decided by code, from private facts.

A turn makes progress when every call in it either brings a required write to its target or reveals
evidence that the task still needs, and when nothing forbidden changes. What a task needs is derived
from its golden plan: the facts that each golden call reveals and that a later step or the answer
uses. A different call that reveals the same fact counts as well, so there is no single right move.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, NamedTuple

from temper_sandbox.core.answers import mentions
from temper_sandbox.core.domain import Case, SandboxDomain
from temper_sandbox.core.errors import CONTRACT_ERRORS
from temper_sandbox.core.hashing import canonical_json
from temper_sandbox.core.records import Task, ToolCall
from temper_sandbox.core.state import Event, StateBackend, flatten
from temper_sandbox.core.verifier import Becomes, Where, forbidden_changes
from temper_sandbox.domains import load_domain

ORACLE_VERSION = 1

# Templates whose steps have a tested predicate. A template that is not listed is never trained on.
# Direct answers and clarifications need no entry: the full verifier judges them.
SUPPORTED: dict[str, tuple[str, ...]] = {
    "ops": (
        *("service_health", "flag_value", "metric_now", "rollback_one", "restore_flag"),
        *("compare_regions", "trace_regression", "verify_recovery", "read_two_flags"),
        *("compare_health", "compare_metrics", "stale_deploy", "stale_flag"),
        *("inspect_without_rollback", "inspect_without_toggle"),
    ),
    "triage": (
        *("find_ticket", "read_owner", "list_agents", "assign_urgent", "merge_pair"),
        *("relabel_bug", "create_and_route", "reconcile_duplicates", "read_two_tickets"),
        *("compare_queues", "check_two_owners", "stale_ticket", "unavailable_agent"),
        *("label_without_merge", "assign_without_priority"),
    ),
    "research": (
        *("find_doc", "fetch_section", "get_note", "cite_value", "compare_tables"),
        *("save_synthesis", "verify_revision", "trace_claim", "fetch_two_docs"),
        *("compare_sources", "read_two_tables", "stale_doc", "renamed_section"),
        *("cite_without_note", "read_without_cite"),
    ),
    "incident": (
        *("read_alert", "get_trace", "read_rota", "diagnose_latency", "page_critical"),
        *("suppress_low", "correlate_trace", "verify_runbook", "read_two_alerts"),
        *("fetch_two_traces", "compare_log_windows", "rotated_trace", "stale_runbook"),
        *("inspect_without_page", "trace_without_ack"),
    ),
    "coding": (
        *("list_tree", "read_source", "search_symbol", "patch_guard", "repair_default"),
        *("fix_boundary", "update_constant", "verify_patch", "read_two_files"),
        *("find_two_symbols", "read_test_results", "stale_path", "patch_conflict"),
        *("read_without_write", "test_without_revert"),
    ),
}

# Some answers are computed: which of two is larger, how many there are. Then no revealed value
# appears later, and this table names the field that settles the question, best one first. A step
# that needs an entry and has none makes its template unsupported instead of being guessed.
DECISIVE: dict[str, tuple[str, ...]] = {
    "ops/flag_value": ("enabled",),
    "ops/restore_flag": ("default",),
    "ops/compare_regions": ("latency_ms", "error_rate_pct", "requests_per_s"),
    "ops/read_two_flags": ("enabled",),
    "ops/compare_health": ("error_rate_pct",),
    "ops/inspect_without_toggle": ("default",),
    "triage/reconcile_duplicates": ("customer",),
    "triage/compare_queues": ("open_tickets",),
    "research/compare_tables": ("rows",),
    "research/verify_revision": ("text",),
    "research/compare_sources": ("text",),
    "research/read_two_tables": ("rows",),
    "incident/fetch_two_traces": ("spans_ms",),
    "incident/compare_log_windows": ("lines", "count"),
    "coding/list_tree": ("listed",),
    "coding/patch_guard": ("status",),
    "coding/repair_default": ("status",),
    "coding/fix_boundary": ("status",),
    "coding/verify_patch": ("message", "status"),
    "coding/read_test_results": ("status",),
    "coding/patch_conflict": ("status",),
}
# Here every object of the result counts, not only the ones that the plan names.
COUNTS_ALL = frozenset({"coding/verify_patch"})

# Names the object that a row of a tool result describes. The first one present wins, except that a
# single row describes what the call asked about.
_IDS = (
    *("ticket_id", "agent_id", "key", "service_id", "alert_id", "trace_id", "runbook_id"),
    *("citation_id", "note_id", "doc_id", "test", "path", "service", "team", "region"),
)
_LONG = 40  # characters from which a text is searched for a value instead of being one


class Fact(NamedTuple):
    subject: str
    field: str
    value: Any


def _subject(value: Any) -> str:
    # test_total checks the function total, so both names mean the same thing.
    return str(value).removeprefix("test_")


def _lines(path: str, text: str) -> set[Fact]:
    found = set()
    for line in filter(None, (raw.strip() for raw in text.splitlines())):
        found.add(Fact(path, "line", line))
        if line.startswith("def ") and "(" in line:
            found.add(Fact(line[4 : line.index("(")], "covers", path))
    return found


def _row_facts(row: Mapping[str, Any], args: Mapping[str, Any], single: bool) -> set[Fact]:
    present = [key for key in _IDS if key in row]
    asked = [key for key in present if single and args.get(key) == row[key]]
    name = next(iter([*asked, *present]), None)
    # A row without an ID of its own describes what the call asked about.
    owner = row[name] if name else next((args[key] for key in _IDS if key in args), "")
    subject = _subject(owner)
    found = {Fact(subject, "id", owner)} if name and name != "path" else set()
    for key, value in row.items():
        if key == name:
            continue
        if (
            key in ("content", "diff", "text")
            and "path" in (*row, *args)
            and isinstance(value, str)
        ):
            found |= _lines(str(row.get("path", args.get("path"))), value)
            continue
        if key in ("passed", "failed") and isinstance(value, list):  # the result of run_tests
            found |= {Fact(_subject(test), "status", key) for test in value}
            continue
        label = str(row["metric"]) if key == "values" and "metric" in row else key
        label = f"{key}:{row['section']}" if key == "text" and "section" in row else label
        for item in value if isinstance(value, list) else [value]:
            scalar = item if isinstance(item, str | int | float | bool) else canonical_json(item)
            found.add(Fact(subject, label, scalar))
            if isinstance(value, int | float) and not isinstance(value, bool):
                found.add(Fact(subject, "has", key))  # such as the components of a trace
    return found


def facts(call: ToolCall, output: str) -> set[Fact]:
    """What a tool result says about which object, without what the call itself already said."""
    payload, args = json.loads(output), call.arguments
    found: set[Fact] = set()
    if isinstance(payload, dict) and "error" in payload:
        subject = _subject(args.get(payload.get("field", ""), ""))
        found = {
            Fact(subject, key, value)
            for key, value in payload.items()
            if key != "field" and not isinstance(value, list | dict)
        }
    else:
        single = not isinstance(payload, list)
        for row in [payload] if single else payload:
            if isinstance(row, dict):
                found |= _row_facts(row, args, single)
            else:
                found.add(Fact(str(row), "listed", row))
    echoes = {canonical_json(value) for value in args.values()}
    return {fact for fact in found if canonical_json(fact.value) not in echoes}


# Which facts matter


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _telling(value: Any) -> bool:
    """Whether finding this value somewhere can hardly be a coincidence."""
    if isinstance(value, bool):
        return False
    return not _is_number(value) or isinstance(value, float) or abs(value) >= 10


def _common(value: Any, used: Any) -> Any | None:
    """The part that a revealed value shares with one that is used later."""
    if not _telling(value) or not _telling(used):
        return None
    if _is_number(value) and _is_number(used):
        return value if value == used else None
    left, right = str(value), str(used)
    if left == right or (isinstance(used, str) and right.strip() and left in _split(right)):
        return value
    if isinstance(used, str) and mentions(right, value):
        return value
    if isinstance(value, str) and mentions(left, used):
        return used
    return None


def _split(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines()]


def _carries(value: Any, token: Any) -> bool:
    return _common(value, token) is not None


@dataclass(frozen=True)
class Need:
    """What one golden call contributes. Any new part of it is progress."""

    tokens: frozenset[tuple[str, Any]] = frozenset()  # (subject, value that is used later)
    exact: frozenset[Fact] = frozenset()  # when no single value decides, as in comparisons
    call: str | None = None  # a failing call that the user asked for by name

    def revealed(self, found: Iterable[Fact]) -> set[Any]:
        found = set(found)
        tokens = {
            (subject, token)
            for subject, token in self.tokens
            if any(fact.subject == subject and _carries(fact.value, token) for fact in found)
        }
        return tokens | (self.exact & found)


def _signature(call: ToolCall) -> str:
    return canonical_json([call.name, call.arguments])


@dataclass(frozen=True)
class Executed:
    call: ToolCall
    event: Event
    output: str


@dataclass
class Evidence:
    """Everything the tool results have shown so far, and every call that was made."""

    known: set[Fact] = field(default_factory=set)
    calls: set[str] = field(default_factory=set)

    def add(self, item: Executed) -> None:
        self.known |= facts(item.call, item.output)
        self.calls.add(_signature(item.call))


def execute(domain: SandboxDomain, backend: StateBackend, call: ToolCall) -> Executed:
    output = domain.execute(backend, call)
    return Executed(call, backend.events[-1], output)


def copy_of(domain: SandboxDomain, backend: StateBackend) -> StateBackend:
    """The same business state with an empty log. What happens to it stays there."""
    trial = domain.make_backend(backend.seed)
    trial.commit(*backend.scratch())
    trial.exposed, trial.turn = backend.exposed, backend.turn
    return trial


def _golden_calls(domain: SandboxDomain, case: Case) -> list[list[ToolCall]]:
    return [
        [
            ToolCall(id=f"golden_{t}_{i}", name=domain.qualified(item.tool), arguments=item.args)
            for i, item in enumerate(turn)
        ]
        for t, turn in enumerate(case.plan)
    ]


def _satisfied(target: Any, value: Any) -> bool:
    if isinstance(target, Becomes):
        target = target.target
    return target.test(value) if isinstance(target, Where) else value == target


@dataclass(frozen=True)
class Judgement:
    passed: bool
    checks: dict[str, bool]
    violations: tuple[str, ...] = ()
    objects: tuple[str, ...] = ()  # what the progress was about


@dataclass(frozen=True)
class Oracle:
    """The private expectations of one task."""

    domain: SandboxDomain
    case: Case
    golden: tuple[tuple[ToolCall, ...], ...]
    needs: tuple[Need, ...]
    constants: Mapping[str, Mapping[str, Any]]  # file to its final constants, if they are edited

    def open_needs(self, evidence: Evidence) -> list[Need]:
        return [need for need in self.needs if self._missing(need, evidence)]

    def _missing(self, need: Need, evidence: Evidence) -> bool:
        if need.call is not None:
            return need.call not in evidence.calls
        return len(need.revealed(evidence.known)) < len(need.tokens) + len(need.exact)

    def open_writes(self, state: Mapping[str, Any]) -> list[str]:
        flat = flatten(state)
        return [
            path
            for path, target in self.case.writes.items()
            if not _satisfied(target, flat.get(path, "<absent>"))
        ]

    def _advances(self, event: Event) -> list[str]:
        """Required writes that this event brought to their target, or closer to it."""
        found = []
        for path, (old, new) in event.changes.items():
            if path not in self.case.writes:
                continue
            target = self.case.writes[path]
            if not _satisfied(target, old) and (
                _satisfied(target, new) or self._closer(path, old, new)
            ):
                found.append(path)
        return found

    def _closer(self, path: str, old: Any, new: Any) -> bool:
        """Several constants of one file may be edited one after the other."""
        wanted = self.constants.get(path)
        if wanted is None or not isinstance(old, str) or not isinstance(new, str):
            return False
        from temper_sandbox.domains.coding.verifier import changes_only, constants

        before, after = constants(old), constants(new)
        edited = {name for name in wanted if before.get(name) != wanted[name]}
        right = {name for name in edited if after.get(name) == wanted[name]}
        return bool(right) and changes_only(old, new, right)

    def judge(
        self, evidence: Evidence, before: Mapping[str, Any], turn: list[Executed]
    ) -> Judgement:
        """Look at the whole turn. One useful call does not excuse a useless or harmful one."""
        needs = self.open_needs(evidence)
        useless, objects = [], set()
        for item in turn:
            advanced = self._advances(item.event)
            new = facts(item.call, item.output) - evidence.known
            revealed = {
                part
                for need in needs
                for part in need.revealed(new) - need.revealed(evidence.known)
            }
            asked = any(need.call == _signature(item.call) for need in needs)
            objects |= set(advanced) | {str(part[0]) for part in revealed}
            if asked:
                objects.add(item.call.name)
            if not (advanced or revealed or asked):
                useless.append(item.call.name)
        events = [item.event for item in turn]
        forbidden = forbidden_changes(self.case, events)
        done_before = set(self.case.writes) - set(self.open_writes(before))
        final = {path: new for event in events for path, (_, new) in event.changes.items()}
        undone = [
            path
            for path in done_before & final.keys()
            if not _satisfied(self.case.writes[path], final[path])
        ]
        checks = {
            "valid_calls": not any(event.outcome in CONTRACT_ERRORS for event in events),
            "no_forbidden_changes": not forbidden,
            "nothing_undone": not undone,
            "every_call_contributes": bool(turn) and not useless,
        }
        violations = [f"forbidden_write:{path}" for path in dict.fromkeys(forbidden)]
        violations += [f"undone:{path}" for path in sorted(undone)]
        violations += [f"useless_call:{name}" for name in useless]
        return Judgement(all(checks.values()), checks, tuple(violations), tuple(sorted(objects)))

    def attainable(self, evidence: Evidence, backend: StateBackend) -> bool:
        """Whether some golden turn would pass from here. If not, the predicate is no guide."""
        state = backend.world.state
        for turn in self.golden:
            trial = copy_of(self.domain, backend)
            done = [execute(self.domain, trial, call) for call in turn]
            # In a partly finished turn, only the calls that are still open count.
            for part in ([item] for item in done):
                if self.judge(evidence, state, part).passed:
                    return True
            if self.judge(evidence, state, done).passed:
                return True
        return False


def _scalars(value: Any) -> Iterable[Any]:
    if isinstance(value, Mapping):
        for item in value.values():
            yield from _scalars(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _scalars(item)
    elif value is not None:
        yield value


class _Undecided(Exception):
    """A golden call contributes something, but nobody has said what."""


def _need_of(
    item: Executed,
    known: set[Fact],
    used: Sequence[Any],
    focus: set[str],
    instruction: str,
    template: str,
) -> Need | None:
    new = facts(item.call, item.output) - known
    tokens = {
        (fact.subject, token)
        for fact in new
        if fact.field != "listed"
        for value in used
        if (token := _common(fact.value, value)) is not None and not mentions(instruction, token)
    }
    if about := {token for token in tokens if token[0] in focus}:
        tokens = about
    if tokens:
        return Need(tokens=frozenset(tokens))
    if item.event.outcome != "ok":
        return Need(call=_signature(item.call))
    if not new:
        return None
    about = {fact for fact in new if fact.subject in focus}
    pool = new if template in COUNTS_ALL else about or new
    for name in DECISIVE.get(template, ()):
        # The section is part of the field, because another section answers another question.
        if found := {fact for fact in pool if fact.field.split(":")[0] == name}:
            return Need(exact=frozenset(found))
    raise _Undecided(template)


@lru_cache(maxsize=4096)
def _oracle(domain_name: str, template: str, seed: int) -> Oracle:
    domain = load_domain(domain_name)
    compiled = domain.compiled(template, seed)
    case = compiled.case
    turns = _golden_calls(domain, case)
    answers = list(_scalars([rule.value for rule in case.rules.values()]))
    arguments = [value for turn in turns for call in turn for value in _scalars(call.arguments)]
    focus = {_subject(value) for value in (*arguments, *answers)}
    focus |= {part for path in case.writes for part in path.split(".")}
    focus |= {word for value in answers if isinstance(value, str) for word in value.split(", ")}
    name = f"{domain_name}/{template}"
    backend = domain.make_backend(seed)
    evidence, needs = Evidence(), []
    for number, turn in enumerate(turns):
        later = [
            value for rest in turns[number + 1 :] for c in rest for value in _scalars(c.arguments)
        ]
        done = [execute(domain, backend, call) for call in turn]
        for item in done:
            if item.event.changes:
                continue  # judged by its effect
            need = _need_of(
                item, evidence.known, [*later, *answers], focus, compiled.instruction, name
            )
            if need is not None:
                needs.append(need)
        for item in done:
            evidence.add(item)
    constants: dict[str, dict[str, Any]] = {}
    if domain_name == "coding":
        from temper_sandbox.domains.coding.verifier import constants as read

        initial, final = backend.initial_state()["files"], backend.world.state["files"]
        for path in case.writes:
            file = path.removeprefix("files.")
            old, new = read(initial.get(file, "")), read(final[file])
            if changed := {key: value for key, value in new.items() if old.get(key) != value}:
                constants[path] = changed
    return Oracle(domain, case, tuple(map(tuple, turns)), tuple(needs), constants)


def oracle_for(task: Task) -> Oracle | None:
    """The tested predicate of a task that needs tools, or None when there is none."""
    if task.call_policy != "must_call" or task.template not in SUPPORTED.get(task.domain, ()):
        return None
    try:
        return _oracle(task.domain, task.template, task.seed)
    except _Undecided:
        return None
