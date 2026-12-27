"""Install the pinned llama.cpp release. Uses the standard library and git only.

    python install_llama_cpp.py configs/export/llama_cpp.json /opt/llama.cpp cpu source
    python install_llama_cpp.py configs/export/llama_cpp.json /opt/llama.cpp cuda cudart

Release archives are checked against their SHA-256 digest. The converter script comes from the
repository at the same commit, which git verifies.
"""

import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path


def fetch(url: str, sha256: str, target: Path) -> None:
    with tempfile.NamedTemporaryFile(suffix=".tar.gz") as archive:
        with urllib.request.urlopen(url, timeout=600) as response:
            shutil.copyfileobj(response, archive)
        archive.flush()
        with open(archive.name, "rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != sha256:
            raise SystemExit(f"{url} has digest {actual}, not {sha256}")
        with tempfile.TemporaryDirectory(dir=target) as scratch, tarfile.open(archive.name) as tar:
            tar.extractall(scratch, filter="data")
            (folder,) = Path(scratch).iterdir()  # every archive holds one folder
            for item in folder.iterdir():
                destination = target / item.name
                if destination.exists() or destination.is_symlink():
                    destination.unlink()
                shutil.move(item, destination)


def clone(pins: dict[str, str], target: Path) -> None:
    shutil.rmtree(target, ignore_errors=True)
    command = ["git", "-c", "advice.detachedHead=false", "clone", "--quiet", "--depth", "1"]
    subprocess.run([*command, "--branch", pins["tag"], pins["repository"], target], check=True)
    head = subprocess.run(
        ["git", "-C", target, "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    if head != pins["commit"]:
        raise SystemExit(f"{pins['tag']} is now {head}, not {pins['commit']}")
    shutil.rmtree(target / ".git")


def main(pins_file: str, directory: str, *parts: str) -> None:
    pins, root = json.loads(Path(pins_file).read_text("utf-8")), Path(directory)
    (root / "bin").mkdir(parents=True, exist_ok=True)
    for part in parts:
        if part == "source":
            clone(pins, root / "source")
        else:
            archive = pins["archives"][part]
            fetch(archive["url"], archive["sha256"], root / "bin")
    marker = {"tag": pins["tag"], "commit": pins["commit"], "parts": sorted(parts)}
    (root / "installed.json").write_text(json.dumps(marker) + "\n", "utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
