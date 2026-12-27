import json

import pytest
from temper_train.reviews import ReviewError, open_findings, write_sheet


def test_a_review_sheet_holds_ids_and_no_text(tmp_path):
    row = {"prompt_id": "p", "slot": 1, "task_id": "t", "kind": "call", "total": 0.4, "codes": []}
    private = row | {"prompt": "secret prompt", "completion": "secret text", "parts": {}}
    source = tmp_path / "review-000100.json"
    found = {"step": 100, "seed": 1, "sampled": [private], "paid_failures": [private]}
    source.write_text(json.dumps(found), "utf-8")
    path = write_sheet(source, tmp_path / "reviews", "grpo-a", "wandb://x")
    assert path.name == "grpo-a-step-100.json" and "secret" not in path.read_text("utf-8")
    assert open_findings(path) == 3
    with pytest.raises(ReviewError, match="never overwritten"):
        write_sheet(source, tmp_path / "reviews", "grpo-a", "wandb://x")
    document = json.loads(path.read_text("utf-8"))
    document["reviewer"] = "someone"
    for entry in (*document["sampled"], *document["paid_failures"]):
        entry["finding"] = "nothing odd"
    path.write_text(json.dumps(document), "utf-8")
    assert open_findings(path) == 0
