"""Record what an image contains, after checking it against the lock.

Usage: write_image_json.py <group> <code sha>
"""

import hashlib
import json
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

TARGET = Path("/opt/temper/image.json")
PIN = re.compile(r"^([A-Za-z0-9._-]+)==([^\s;]+)")


def main() -> None:
    group, code_sha = sys.argv[1:]
    if not re.fullmatch(r"[0-9a-f]{40}", code_sha):
        sys.exit("CODE_SHA must be a full commit ID; build with infra/docker/build.sh")
    command = ["uv", "export", "--frozen", "--no-default-groups", "--group", group]
    command += ["--no-hashes", "--no-emit-workspace", "--no-annotate", "--no-header"]
    exported = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    locked = dict(match.groups() for line in exported.splitlines() if (match := PIN.match(line)))
    installed = {name: metadata.version(name) for name in locked}
    drift = {n: (v, installed[n]) for n, v in locked.items() if installed[n] != v}
    if not locked or drift:
        sys.exit(f"installed packages differ from uv.lock: {drift or 'nothing was exported'}")
    document = {
        "group": group,
        "code_sha": code_sha,
        "lock_sha256": hashlib.sha256(Path("uv.lock").read_bytes()).hexdigest(),
        "python": sys.version.split()[0],
        "versions": dict(sorted(locked.items())),
    }
    TARGET.write_text(json.dumps(document, indent=2) + "\n", "utf-8")
    print(f"{group}: {len(locked)} packages match the lock")


if __name__ == "__main__":
    main()
