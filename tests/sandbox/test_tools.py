"""Every tool directly, then every tool against arbitrary input."""

import json

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from temper_sandbox.core.domain import Call, call
from temper_sandbox.core.errors import CONTRACT_ERRORS, WORLD_ERRORS, InternalToolError
from temper_sandbox.core.records import ToolCall
from temper_sandbox.core.state import World, changes, snapshot_hash
from temper_sandbox.core.tool import NoArgs, ToolArgs, ToolRegistry
from temper_sandbox.domains import DOMAINS, load_domain

SEED = 101


def first(table, where=lambda row: True):
    return next((key, row) for key, row in sorted(table.items()) if where(row))


def valid_calls(name: str, state: dict) -> list[Call]:
    """One call per tool that must succeed. Listed here so that a new tool needs a new line."""
    if name == "ops":
        service, row = first(state["services"], lambda r: r["status"] == "degraded")
        flag, value = first(state["flags"])
        return [
            call("list_services"),
            call("get_service", service_id=service),
            call("get_deploy", service_id=service),
            call("list_deploys", service_id=service),
            call("get_flag", key=flag),
            call("query_metric", service_id=service, metric="latency_ms", points=6),
            call("list_regions"),
            call("get_health", service_id=service),
            call("set_flag", key=flag, enabled=not value["enabled"]),
            call("rollback_deploy", service_id=service, version=row["last_healthy_version"]),
        ]
    if name == "triage":
        ticket, row = first(state["tickets"], lambda r: "question" in r["labels"])
        titles = {}
        for key, other in state["tickets"].items():
            titles.setdefault((other["title"], other["status"]), []).append(key)
        pair = next(keys for keys in titles.values() if len(keys) == 2)
        agent, _ = first(state["agents"], lambda r: r["available"])
        priority = "low" if row["priority"] != "low" else "high"
        return [
            call("search_tickets", query=row["product"]),
            call("get_ticket", ticket_id=ticket),
            call("list_agents", team=state["agents"][agent]["team"]),
            call("create_ticket", title="new", product="beam"),
            call("add_label", ticket_id=ticket, label="docs"),
            call("remove_label", ticket_id=ticket, label="question"),
            call("assign", ticket_id=ticket, agent_id=agent),
            call("add_note", ticket_id=ticket, text="hello"),
            call("set_priority", ticket_id=ticket, priority=priority),
            call("merge_duplicates", survivor_id=pair[0], duplicate_id=pair[1]),
        ]
    if name == "research":
        doc, row = first(state["docs"])
        fact = {"subject": row["subject"], "topic": "depth", "year": row["year"]}
        return [
            call("search_corpus", query=row["subject"]),
            call("fetch_doc", doc_id=doc, section="depth"),
            call("list_sections", doc_id=doc),
            call("extract_table", doc_id=doc),
            call("lookup_fact", **fact),
            call("list_sources", subject=row["subject"]),
            call("get_note", note_id=first(state["notes"])[0]),
            call("list_citations"),
            call("save_note", title="t", body="b"),
            call("cite", doc_id=doc, section="depth", claim="c"),
        ]
    if name == "incident":
        alert, row = first(state["alerts"])
        return [
            call("list_alerts", severity="low"),
            call("get_alert", alert_id=alert),
            call("grep_logs", service=row["service"], text="error"),
            call("get_trace", trace_id=row["trace_id"]),
            call("list_runbooks"),
            call("get_oncall", team=row["team"]),
            call("run_runbook", runbook_id=first(state["runbooks"])[0], alert_id=alert),
            call(
                "page_oncall",
                alert_id=alert,
                person=state["rota"][row["team"]]["primary"],
                reason="r",
            ),
            call("acknowledge", alert_id=alert),
            call("add_timeline_entry", alert_id=alert, text="t"),
        ]
    if name == "coding":
        edited = next(p for p, t in state["files"].items() if state["originals"][p] != t)
        path, text = first(state["files"])
        return [
            call("list_files"),
            call("read_file", path=path),
            call("search_code", text="def "),
            call("run_tests"),
            call("get_diff"),
            call("list_tests"),
            call("get_test_result", test=first(state["checks"])[0]),
            call("write_file", path="src/new.py", content="A = 1\n"),
            call("apply_patch", path=path, old=text, new="B = 2\n"),
            call("revert_file", path=edited),
        ]
    pr_id, row = first(state["prs"])
    path, lines = first(row["files"])
    target = {"pr_id": pr_id, "path": path}
    return [
        call("list_changed_files", pr_id=pr_id),
        call("get_diff", **target),
        call("get_file", **target),
        call("get_ci_status", pr_id=pr_id),
        call("list_checks", pr_id=pr_id),
        call("list_comments", pr_id=pr_id),
        call("get_review", pr_id=pr_id),
        call("comment_line", **target, line=int(first(lines)[0]), body="b"),
        call("request_changes", pr_id=pr_id, reason="r"),
        call("approve", pr_id=pr_id),
    ]


@pytest.mark.parametrize("name", DOMAINS)
def test_every_tool_works_and_declares_its_effect(name):
    domain = load_domain(name)
    backend = domain.make_backend(SEED)
    calls = valid_calls(name, backend.initial_state())
    assert sorted(domain.qualified(item.tool) for item in calls) == [s.name for s in domain.tools()]
    for item in calls:
        spec = domain.registry.get(domain.qualified(item.tool)).spec
        before = backend.snapshot()
        (event,) = domain.play(backend, [[item]])
        assert event.outcome == "ok", (item, event)
        assert bool(event.changes) == spec.mutates, item
        assert (snapshot_hash(backend) != event.before_hash) == spec.mutates
        if not spec.mutates:
            assert backend.snapshot() == before


@pytest.mark.parametrize("name", DOMAINS)
def test_schemas_describe_every_argument(name):
    for spec in load_domain(name).tools():
        schema = spec.parameters
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert "$defs" not in schema, "models see one flat schema"
        assert len(spec.description) > 15
        assert '"title": "' not in json.dumps(schema)


JSON_VALUES = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.integers(min_value=-(2**70), max_value=2**70)
    | st.floats()
    | st.text(max_size=20)
    | st.sampled_from(["", "\ud800", "../../etc/passwd", "0", "17", "a" * 5000]),
    lambda inner: (
        st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=8), inner, max_size=3)
    ),
    max_leaves=6,
)


@st.composite
def requests(draw, name):
    """Random calls that mix real fields and IDs with garbage, wrong tools and missing keys."""
    domain = load_domain(name)
    state = domain.make_backend(SEED).initial_state()
    base = draw(st.sampled_from(valid_calls(name, state)))
    arguments = dict(base.args)
    for key in draw(st.sets(st.sampled_from([*arguments, "extra", "severity"]), max_size=3)):
        if draw(st.booleans()):
            arguments[key] = draw(JSON_VALUES)
        else:
            arguments.pop(key, None)
    tools = [domain.qualified(base.tool)] * 6 + ["ops.get_flag", "nope", "a.b.c"]
    return ToolCall(id="call_1_0", name=draw(st.sampled_from(tools)), arguments=arguments)


@pytest.mark.parametrize("name", DOMAINS)
@settings(max_examples=120, deadline=None, suppress_health_check=list(HealthCheck))
@given(data=st.data())
def test_arbitrary_arguments_never_crash_or_leak(name, data):
    domain = load_domain(name)
    backend = domain.make_backend(SEED)
    before = backend.snapshot()
    output = json.loads(domain.execute(backend, data.draw(requests(name))))
    (event,) = backend.events
    if event.outcome == "ok":
        assert bool(event.changes) == (backend.snapshot() != before)
        return
    assert output["error"] == event.outcome
    assert event.outcome in CONTRACT_ERRORS | WORLD_ERRORS
    assert backend.snapshot() == before
    assert event.changes == {}


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({"service_id": "svc-checkout"}, {"error": "missing_argument", "field": "version"}),
        ({"service_id": "nope", "version": 17}, {"error": "not_found", "field": "service_id"}),
        ({"service_id": "svc-checkout", "version": True}, "invalid_type"),
        ({"service_id": "svc-checkout", "version": 17.0}, "invalid_type"),
        ({"service_id": "svc-checkout", "version": 0}, "invalid_value"),
        ({"service_id": "svc-checkout", "version": 10**30}, "invalid_value"),
        ({"service_id": None, "version": 17}, "invalid_type"),
        ({"service_id": "svc-checkout", "version": float("nan")}, "invalid_value"),
    ],
)
def test_errors_are_structured(arguments, expected):
    ops = load_domain("ops")
    backend = ops.make_backend(SEED)
    request = ToolCall(id="c", name="ops.rollback_deploy", arguments=arguments)
    output = json.loads(ops.execute(backend, request))
    assert output == expected if isinstance(expected, dict) else output["error"] == expected


def test_rejected_values_are_not_echoed():
    ops = load_domain("ops")
    request = ToolCall(id="c", name="ops.get_flag", arguments={"key": ["private-value"]})
    assert "private-value" not in ops.execute(ops.make_backend(SEED), request)


# The registry


def test_a_duplicate_name_fails_at_registration():
    registry = ToolRegistry("demo")

    def twice(world: World, args: NoArgs):
        """Does nothing at all."""

    registry.tool()(twice)
    with pytest.raises(ValueError, match="registered twice"):
        registry.tool()(twice)


def test_a_field_named_title_survives_schema_cleaning():
    registry = ToolRegistry("demo")

    class Named(ToolArgs):
        title: str

    def save(world: World, args: Named):
        """Save something under a title."""

    registry.tool(mutates=True)(save)
    assert registry.specs()[0].parameters["properties"] == {"title": {"type": "string"}}


@pytest.mark.parametrize("fault", ["crash", "hidden write"])
def test_our_own_bugs_are_not_scored(fault, monkeypatch):
    ops = load_domain("ops")

    def broken(world, args):
        if fault == "crash":
            raise KeyError("bug")
        world.state["flags"].clear()

    tool = ops.registry.get("ops.list_services")
    monkeypatch.setitem(
        ops.registry._tools, "ops.list_services", type(tool)(tool.spec, tool.args, broken)
    )
    backend = ops.make_backend(SEED)
    with pytest.raises(InternalToolError):
        ops.execute(backend, ToolCall(id="c", name="ops.list_services", arguments={}))
    assert backend.snapshot()["state"] == backend.initial_state()


def test_changes_list_created_changed_and_removed_leaves():
    before = {"a": {"x": 1, "y": 2}, "empty": {}}
    after = {"a": {"x": 1, "y": 3}, "empty": {"new": {"z": [1]}}}
    assert changes(before, after) == {"a.y": [2, 3], "empty.new.z": ["<absent>", [1]]}
    assert changes(after, before) == {"a.y": [3, 2], "empty.new.z": [[1], "<absent>"]}
