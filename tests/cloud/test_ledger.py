from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from multiprocessing import get_context

import pytest
from support import BATCH, DOLLAR, NOW, make_plan, reserve_one
from temper_cloud.ledger import AmbiguousReferenceError, Ledger
from temper_cloud.money import affordable_seconds, charge, micro_usd
from temper_cloud.prices import (
    AS_OF,
    Rate,
    UnknownRateError,
    modal_rate,
    require_fresh,
    runpod_rate,
)
from temper_cloud.resolve import LaunchRefusedError

CAP = 150 * DOLLAR


@pytest.fixture
def ledger(tmp_path):
    return Ledger(tmp_path / "state" / "launches.sqlite")


def plan(tmp_path, run="r1", attempt="a1", **options):
    return make_plan(tmp_path, run_id=run, attempt=attempt, **options)


def test_money_never_rounds_in_the_spenders_favour():
    assert micro_usd("0.0000019") == 1
    assert charge(1_990_800, 1) == 553
    assert charge(1, 1) == 1
    assert affordable_seconds(3 * DOLLAR, 2 * DOLLAR) == 5400


def test_reservation_then_settlement(tmp_path, ledger):
    ledger.reserve(plan(tmp_path), CAP)
    assert ledger.monthly_remaining(CAP, NOW) == CAP - 1_090_000
    ledger.update("a1", state="done", settled=40_000)
    assert ledger.monthly_remaining(CAP, NOW) == CAP - 40_000
    assert ledger.run_spend("r1") == 40_000
    next_month = NOW + timedelta(days=10)
    assert ledger.monthly_remaining(CAP, next_month) == CAP


def test_a_run_has_one_live_attempt(tmp_path, ledger):
    ledger.reserve(plan(tmp_path), CAP)
    with pytest.raises(LaunchRefusedError, match="already has attempt a1"):
        ledger.reserve(plan(tmp_path, attempt="a2"), CAP)
    ledger.update("a1", state="stopped")
    ledger.reserve(plan(tmp_path, attempt="a2"), CAP)


def test_an_exhausted_cap_refuses(tmp_path, ledger):
    with pytest.raises(LaunchRefusedError, match="monthly_balance has"):
        ledger.reserve(plan(tmp_path), 1_000_000)
    assert ledger.attempts() == []


@pytest.mark.parametrize("pool", ["threads", "processes"])
def test_concurrent_reservations_serialize(tmp_path, pool):
    """Eight launches compete for a balance that covers three."""
    path = tmp_path / "launches.sqlite"
    Ledger(path)
    plans = [plan(tmp_path, f"r{i}", f"a{i}") for i in range(8)]
    work = [(path, p, 3 * p.reserved + 10) for p in plans]
    if pool == "threads":
        with ThreadPoolExecutor(8) as executor:
            accepted = list(executor.map(reserve_one, work))
    else:
        with get_context("spawn").Pool(4) as workers:
            accepted = workers.map(reserve_one, work)
    assert sum(accepted) == 3
    assert len(Ledger(path).attempts()) == 3


def test_lookup_by_attempt_run_and_name(tmp_path, ledger):
    ledger.reserve(plan(tmp_path), CAP)
    for reference in ("a1", "r1", BATCH["name"]):
        assert ledger.find(reference)["attempt_id"] == "a1"
    ledger.reserve(plan(tmp_path, "r2", "a2"), CAP)
    with pytest.raises(AmbiguousReferenceError, match=r"r1.*r2"):
        ledger.find(BATCH["name"])
    ledger.update("a1", state="done")
    assert ledger.find(BATCH["name"])["attempt_id"] == "a2"
    with pytest.raises(KeyError):
        ledger.find("absent")


def test_unknown_or_stale_prices_fail_closed():
    with pytest.raises(UnknownRateError):
        runpod_rate(["NVIDIA H200"])
    with pytest.raises(UnknownRateError):
        modal_rate("H200", 1, 1)
    require_fresh(AS_OF)
    with pytest.raises(UnknownRateError, match="refresh"):
        require_fresh(AS_OF + timedelta(days=31))


def test_modal_rate_includes_cpu_and_memory():
    rate = modal_rate("L40S", 4, 32)
    assert rate == Rate("modal", "L40S", gpu=1_990_800, cpu=188_640, memory=255_744)
    assert rate.total == 2_435_184
