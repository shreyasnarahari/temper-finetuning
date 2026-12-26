import pytest
from enginekit import QUOTAS
from hypothesis import given, settings
from hypothesis import strategies as st
from temper_engine.config import BEHAVIORS, Quotas
from temper_engine.quotas import Population, Row, observed, select
from temper_sandbox.core.domain import call
from temper_sandbox.core.records import ToolCall
from temper_sandbox.domains import load_domain

PRODUCTION = Quotas.model_validate({**QUOTAS, "template_share": 0.02})


def test_the_production_table():
    assert PRODUCTION.minima(6000) == {
        "no_call": 900,
        "clarify": 600,
        "parallel": 900,
        "three_calls": 1800,
        "error_recovery": 600,
    }
    assert PRODUCTION.template_cap(6000) == 120
    assert PRODUCTION.minima(7)["no_call"] == 2  # minimums round up
    assert PRODUCTION.template_cap(149) == 2  # the cap rounds down


def test_minimums_that_cannot_fit_are_refused():
    with pytest.raises(ValueError, match="more than the whole"):
        Quotas(minimum={"no_call": 0.6, "clarify": 0.5}, template_share=0.1)


def hundred():
    """100 rows: 14 direct, 10 clarify, 15 parallel, 29 multi-step, 10 recovery, two surplus."""
    kinds = [("no_call",)] * 14 + [("clarify",)] * 10 + [("parallel",)] * 15
    kinds += [("three_calls",)] * 19 + [("three_calls", "error_recovery")] * 10 + [()] * 32
    rows = [Row(f"r{i:03}", f"ops/t{i // 2:02}", kind) for i, kind in enumerate(kinds)]
    return Population(rows, 100, PRODUCTION)


def test_two_deficits_are_filled_by_replacing_surplus_rows():
    population = hundred()
    assert population.deficits() == {"no_call": 1, "three_calls": 1}
    direct = Row("direct", "ops/new", ("no_call",))
    multi = Row("multi", "ops/new", ("three_calls",))
    third = Row("third", "ops/new", ("three_calls",))
    result = select(population, [direct, multi, third])
    assert result.accepted == [direct, multi]
    assert [row.behaviors for row in result.displaced] == [(), ()]
    assert result.deferred == {"third": "template_full"}
    assert (population.complete, len(population.rows)) == (True, 100)


def test_removing_an_overlapping_row_reopens_every_quota_it_served():
    population = hundred()
    select(population, [Row("a", "x/a", ("no_call",)), Row("b", "x/b", ("three_calls",))])
    both = next(row for row in population.rows if len(row.behaviors) == 2)
    population.remove(both)
    assert population.deficits() == {"three_calls": 1, "error_recovery": 1}
    assert population.open_slots == 1


def test_a_full_population_ignores_rows_that_help_nobody():
    population = hundred()
    result = select(population, [Row("plain", "x/a", ()), Row("parallel", "x/b", ("parallel",))])
    assert result.accepted == []
    assert set(result.deferred.values()) == {"population_full"}


def test_slots_stay_reserved_for_missing_behaviors():
    population = Population([], 10, Quotas.model_validate({**QUOTAS, "template_share": 1}))
    plain = [Row(f"p{i}", f"x/{i}", ()) for i in range(9)]
    result = select(population, plain)
    reserved = sum(population.minima.values())  # 2 + 1 + 2 + 3 + 1
    assert (reserved, len(result.accepted)) == (9, 1)
    assert set(result.deferred.values()) == {"reserved_for_deficits"}


rows = st.lists(
    st.tuples(st.integers(0, 30), st.sets(st.sampled_from(BEHAVIORS), max_size=3)), max_size=120
)


@settings(max_examples=150, deadline=None)
@given(rows)
def test_a_good_supply_always_completes_the_quotas(found):
    """Whatever arrives first, single-behavior rows can still fill every quota afterwards."""
    population = Population([], 50, Quotas.model_validate({**QUOTAS, "template_share": 0.1}))
    select(population, [Row(f"r{i}", f"x/{t}", tuple(b)) for i, (t, b) in enumerate(found)])
    assert sum(population.deficits().values()) <= population.open_slots
    supply = [Row(f"{b}{i}", f"{b}/{i}", (b,)) for b in BEHAVIORS for i in range(50)]
    select(population, [*supply, *(Row(f"o{i}", f"other/{i}", ()) for i in range(50))])
    assert population.complete
    assert max(population.templates.values()) <= population.cap


# Observed behavior


def events(template, plan):
    ops = load_domain("ops")
    task = ops.task(template, 101, "train")
    backend = ops.make_backend(101)
    return task, ops.play(backend, plan)


def test_behavior_is_what_happened_not_what_the_template_teaches():
    task, golden = events("stale_flag", load_domain("ops").compiled("stale_flag", 101).case.plan)
    assert observed(task, golden) == ("error_recovery",)
    task, lucky = events("stale_flag", [[call("list_services")]])
    assert observed(task, lucky) == ()


def test_a_failure_followed_by_another_tool_is_no_recovery():
    task, found = events("flag_value", [[call("get_flag", key="nope")], [call("list_services")]])
    assert observed(task, found) == ()


def test_one_row_can_serve_three_quotas():
    ops = load_domain("ops")
    task, backend = ops.task("flag_value", 101, "train"), ops.make_backend(101)
    key = sorted(backend.initial_state()["flags"])[0]
    for turn, calls in enumerate([[{"key": "x"}, {}], [{"key": key}]], 1):
        backend.turn = turn
        for index, arguments in enumerate(calls):
            request = ToolCall(id=f"call_{turn}_{index}", name="ops.get_flag", arguments=arguments)
            ops.execute(backend, request)
    assert observed(task, backend.events) == ("parallel", "three_calls", "error_recovery")


def test_repeating_one_call_is_not_multi_step():
    task, found = events("flag_value", [[call("list_services")]] * 3)
    assert observed(task, found) == ()
