"""One campaign in its own process, stopped by SIGKILL at a chosen point.

python tests/engine_child.py run <directory> [<boundary> <occurrence>]
python tests/engine_child.py compare docs/results/m2/recovery.json
"""

import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from enginekit import campaign, opened
from temper_engine.remote import LocalStore
from temper_engine.snapshots import restore

# Where the process dies, how often that point is passed first, and what the restart should do.
BOUNDARIES = {
    "proposal_committed": (2, "submits only the missing keys"),
    "launched": (30, "asks the attempts in flight again"),
    "reply_received": (31, "asks the lost reply again and counts the extra launch"),
    "attempt_stored": (32, "judges the stored replies without asking again"),
    "audit_opened": (1, "shows the same sample again"),
    "before_commit": (2, "repeats the judgement and commits once"),
    "ledger_committed": (2, "moves the graph on without inserting again"),
    "snapshot_staged": (3, "keeps the previous snapshot valid"),
}


def killer(boundary: str, occurrence: int):
    passed: Counter[str] = Counter()

    def hook(name: str) -> None:
        passed[name] += 1
        if name == boundary and passed[name] == occurrence:
            os.kill(os.getpid(), signal.SIGKILL)

    return hook


def remote(directory: Path) -> LocalStore:
    return LocalStore(directory.parent / f"{directory.name}-remote", "campaign")


async def work(directory: Path, hook) -> dict:
    # A clock that jumps makes every graph step due for a snapshot.
    ticks = iter(range(0, 10**9, 1000))
    options = {"remote": remote(directory), "hook": hook, "clock": lambda: float(next(ticks))}
    async with opened(campaign(), directory, **options) as run:
        outcome = await run.run()
        ledger = run.engine.ledger
        return {
            "status": outcome.status,
            "fingerprint": ledger.fingerprint(),
            "integrity": ledger.integrity(),
            "usage": ledger.usage(),
        }


def killed(directory: Path, boundary: str, occurrence: int) -> None:
    """Run in a forked process until it kills itself. This process never opens the files."""
    child = os.fork()
    if child == 0:
        try:
            asyncio.run(work(directory, killer(boundary, occurrence)))
        finally:
            os._exit(1)  # only reached if the boundary was not
    _, status = os.waitpid(child, 0)
    if not (os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL):
        raise RuntimeError(f"the run was not killed at {boundary}")


def drill(directory: Path, boundary: str) -> dict:
    """Kill a run at one boundary, then start it again."""
    killed(directory, boundary, BOUNDARIES[boundary][0])
    return asyncio.run(work(directory, lambda name: None))


def lost_disk(directory: Path) -> dict:
    """Kill a run, restore its last upload in another place and finish there."""
    killed(directory, "attempt_stored", 40)
    store = remote(directory)
    digest = json.loads(store.read_bytes(store.list_files("snapshots/")[-1]))["campaign_digest"]
    clean = directory.parent / f"{directory.name}-restored"
    taken = restore(store, clean, digest)
    return {"watermark": taken["watermark"], **asyncio.run(work(clean, lambda name: None))}


def spawn(command: str, directory: Path) -> dict:
    result = subprocess.run(
        [sys.executable, __file__, command, str(directory)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr[-3000:])
    return json.loads(result.stdout)


def against(control: dict, found: dict) -> dict:
    return {
        "equal_to_control": found["fingerprint"] == control["fingerprint"],
        "status": found["status"],
        "integrity": found["integrity"],
        "repeated_launches": found["usage"]["repeated_launches"],
        "extra_requests": found["usage"]["requests"] - control["usage"]["requests"],
    }


def compare(base: Path, processes: int) -> dict:
    """Every drill in its own process, next to a control that is never interrupted."""
    with ThreadPoolExecutor(processes) as pool:
        control = pool.submit(spawn, "control", base / "control")
        lost = pool.submit(spawn, "lost-disk", base / "lost-disk")
        found = list(pool.map(lambda name: spawn(name, base / name), BOUNDARIES))
        expected, restored = control.result(), lost.result()
    return {
        "control": expected,
        "interruptions": [
            {"boundary": name, "restart": BOUNDARIES[name][1], **against(expected, result)}
            for name, result in zip(BOUNDARIES, found, strict=True)
        ],
        "cold_restore": {"watermark": restored["watermark"], **against(expected, restored)},
    }


def main(command: str, path: Path) -> None:
    if command == "compare":
        with tempfile.TemporaryDirectory() as scratch:
            found = compare(Path(scratch), 6)
        path.write_text(json.dumps(found, indent=2) + "\n", "utf-8")
        print(json.dumps(found["interruptions"], indent=2))
    elif command == "control":
        print(json.dumps(asyncio.run(work(path, lambda name: None))))
    elif command == "lost-disk":
        print(json.dumps(lost_disk(path)))
    else:
        print(json.dumps(drill(path, command)))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
