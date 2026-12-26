"""The 01F experiment. Rehearsed on the local provider, then checked against live traces."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytest.importorskip("torch")

from support import ROOT
from temper_train.trace import compare, index_updates, read_trace

CLI = Path(sys.executable).with_name("temper-cloud")
LIVE = ROOT / "docs" / "results" / "m0" / "traces"


def launch(state: Path, run_id: str, *options: str) -> tuple[dict, Path]:
    """Run the smoke job through the real CLI. Returns its final report and trace."""
    command = [CLI, "run", "configs/jobs/smoke.yaml", "--provider", "local", "--run-id", run_id]
    environment = {"PATH": "/usr/bin:/bin", "HOME": str(state), "TEMPER_STATE_DIR": str(state)}
    environment["OMP_NUM_THREADS"] = "1"
    result = subprocess.run(
        [*command, *options], cwd=ROOT, env=environment, capture_output=True, text=True, timeout=90
    )
    assert result.returncode == 0, result.stdout + result.stderr
    lines = result.stdout.splitlines()
    attempt = json.loads(lines[0])["attempt_id"]
    trace = state / "local" / "records" / run_id / "attempts" / attempt / "trace.jsonl"
    return json.loads(lines[-1]), trace


@pytest.fixture(scope="module")
def legs(tmp_path_factory):
    state = tmp_path_factory.mktemp("state")
    with ThreadPoolExecutor(3) as pool:  # independent runs
        first = pool.submit(launch, state, "control-a")
        second = pool.submit(launch, state, "control-b")
        cut = pool.submit(launch, state, "moved", "--stop-after-checkpoint", "30")
        results = {"a": first.result(), "b": second.result(), "cut": cut.result()}
    results["resumed"] = launch(state, "moved")
    return results


def test_each_leg_ends_in_the_expected_state(legs):
    assert {name: report["state"] for name, (report, _) in legs.items()} == {
        "a": "done",
        "b": "done",
        "cut": "stopped",
        "resumed": "done",
    }
    assert legs["cut"][0]["detail"]["reason"] == "planned_stop"
    records = {
        name: json.loads(trace.with_name("run.json").read_text("utf-8"))
        for name, (_, trace) in legs.items()
    }
    assert records["cut"]["parent"] is None
    assert records["resumed"]["parent"] == records["cut"]["training"]["checkpoint_revision"]


def check(control_a, control_b, cut, resumed):
    index_updates(control_a, 1, 50, "control a")
    index_updates(cut + resumed, 1, 50, "interrupted and recovery legs together")
    assert compare(control_a, control_b, first=1, last=50).passed, "the environments differ"
    for control in (control_a, control_b):
        assert compare(control, cut, first=1, last=30).passed
        result = compare(control, resumed, first=31, last=50)
        assert len(result.errors) == 20
        assert result.passed, result.as_dict()


def test_the_recovery_leg_matches_both_controls(legs):
    check(*(read_trace(legs[name][1]) for name in ("a", "b", "cut", "resumed")))


@pytest.mark.skipif(not LIVE.exists(), reason="01F has not run on RunPod and Modal yet")
def test_the_live_traces_match():
    names = ("runpod-control", "modal-control", "runpod-interrupted", "modal-recovery")
    check(*(read_trace(LIVE / f"{name}.jsonl") for name in names))
