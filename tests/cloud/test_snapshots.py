"""Provider payloads, frozen. Refresh with UPDATE_SNAPSHOTS=1 and read the diff."""

import json
import os
from pathlib import Path

import pytest
from support import BATCH, SERVE, config, make_plan
from temper_cloud.providers.local import LocalProvider
from temper_cloud.providers.modal import ModalProvider
from temper_cloud.providers.runpod import RunPodProvider

SNAPSHOTS = Path(__file__).parent / "snapshots"


@pytest.mark.parametrize("job", [BATCH, SERVE], ids=lambda job: job["kind"])
@pytest.mark.parametrize("name", ["local", "runpod", "modal"])
def test_payload(name, job, tmp_path):
    providers = {
        "local": lambda: LocalProvider(tmp_path),
        "runpod": lambda: RunPodProvider(config().runpod),
        "modal": lambda: ModalProvider(config().modal),
    }
    payload = providers[name]().render(make_plan(tmp_path, job, name))
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path = SNAPSHOTS / f"{name}-{job['kind']}.json"
    if os.environ.get("UPDATE_SNAPSHOTS"):
        path.write_text(text, "utf-8")
    assert text == path.read_text("utf-8")
