"""Checkpoint stores: one branch of the private model repository per run."""

import time
from collections.abc import Callable
from typing import Any

from temper_engine import remote
from temper_engine.remote import BranchStore as CheckpointStore
from temper_engine.remote import LocalStore, StaleWriterError, StoreError

__all__ = ["CheckpointStore", "HubStore", "LocalStore", "StaleWriterError", "StoreError"]


def branch_name(run_id: str) -> str:
    return f"run/{run_id}"


class HubStore(remote.HubStore):
    def __init__(
        self,
        repo_id: str,
        run_id: str,
        api: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(repo_id, branch_name(run_id), api, sleep=sleep)
