"""Attempt rows for metric and pairing tests."""

from temper_eval.results import AttemptRow


def make_row(task_id="ops/flag_value/1", **changes) -> AttemptRow:
    values = {
        "suite_id": "s",
        "suite": "test",
        "sandbox_hash": "h",
        "task_id": task_id,
        "mode": "greedy",
        "slot": 0,
        "seed": 0,
        "model_id": "m",
        "traj_id": "t",
        "call_policy": "must_call",
        "tags": [],
        "termination": "final_answer",
        "success": True,
        "failed_checks": [],
        "violations": [],
        "steps": 2,
        "optimal_steps": 2,
        "attempted_calls": 1,
        "invalid_calls": 0,
        "invented_calls": 0,
        "exact_calls": 1,
        "eligible_calls": 1,
        "tokens_in": 10,
        "tokens_out": 5,
        "parse_errors": [],
    }
    return AttemptRow.model_validate({**values, **changes})
