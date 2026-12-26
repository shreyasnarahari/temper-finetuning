"""Kill the engine for real, restart it and compare with a run that was never interrupted."""

import pytest

pytest.importorskip("langgraph", reason="needs the engine group")

from engine_child import BOUNDARIES, compare


@pytest.fixture(scope="module")
def drills(tmp_path_factory):
    return compare(tmp_path_factory.mktemp("drills"), processes=3)


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_a_killed_run_ends_like_the_control(drills, boundary):
    row = next(row for row in drills["interruptions"] if row["boundary"] == boundary)
    assert row["equal_to_control"], row
    assert (row["status"], row["integrity"]) == ("complete", "ok")


def test_only_lost_replies_are_paid_for_twice(drills):
    repeated = {row["boundary"]: row["repeated_launches"] for row in drills["interruptions"]}
    in_flight = {name for name, count in repeated.items() if count}
    assert in_flight == {"launched", "reply_received", "attempt_stored"}
    batch = 8 * 3
    assert all(1 < repeated[name] <= batch for name in in_flight)  # several were in flight


def test_a_lost_disk_costs_only_the_time_since_the_last_upload(drills):
    restored = drills["cold_restore"]
    assert restored["equal_to_control"]
    assert 0 < restored["watermark"]["attempts"] < drills["control"]["fingerprint"]["attempt_keys"]
