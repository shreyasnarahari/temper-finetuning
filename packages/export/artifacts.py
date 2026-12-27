"""Build directories: written completely or not at all, and checked before anyone uses them.

A build's folder is named after everything that decides its bytes: the parents' checksums, the
settings and the tools. Another converter or calibration set therefore gets a new folder, and the
finished parent stays valid. The manifest is written last, so a killed build is never taken for a
finished one.
"""

import hashlib
import json
import resource
import shutil
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from temper_sandbox.core.hashing import stable_hash

MANIFEST = "temper.json"
Files = dict[str, dict[str, Any]]


class BuildError(RuntimeError):
    """The build cannot be made or used as configured."""


@dataclass(frozen=True)
class Recipe:
    artifact: str
    precision: str
    parents: Mapping[str, str]  # ID to checksum
    settings: Mapping[str, Any] = field(default_factory=dict)
    tools: Mapping[str, str] = field(default_factory=dict)

    @property
    def digest(self) -> str:
        parts = [dict(self.parents), dict(self.settings), dict(self.tools)]
        return stable_hash([self.artifact, self.precision, *parts])

    def folder(self, workspace: Path) -> Path:
        return workspace / self.artifact / self.digest[:16]


@dataclass(frozen=True)
class Build:
    directory: Path
    manifest: dict[str, Any]

    @property
    def sha256(self) -> str:
        return self.manifest["sha256"]


def file_sha256(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def inventory(directory: Path) -> Files:
    """Every file of a directory but its own manifest."""
    return {
        path.relative_to(directory).as_posix(): {
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path != directory / MANIFEST
    }


def problems(directory: Path, files: Files) -> list[str]:
    """Missing, changed and unexpected files."""
    found = inventory(directory)
    lines = [f"{name} is missing" for name in sorted(files.keys() - found.keys())]
    lines += [f"{name} is not in the manifest" for name in sorted(found.keys() - files.keys())]
    changed = sorted(n for n in files.keys() & found.keys() if files[n] != found[n])
    return lines + [f"{name} does not match its checksum" for name in changed]


def load(directory: Path) -> Build:
    """A finished build whose every file matches. Anything else is refused."""
    path = directory / MANIFEST
    if not path.exists():
        raise BuildError(f"{directory} holds no finished build")
    manifest = json.loads(path.read_text("utf-8"))
    if found := problems(directory, manifest["files"]):
        raise BuildError(f"{directory}: {'; '.join(found[:3])}")
    if manifest["sha256"] != stable_hash(manifest["files"]):
        raise BuildError(f"{directory}: the manifest was edited")
    recipe = Recipe(
        manifest["artifact"],
        manifest["precision"],
        manifest["parents"],
        manifest["settings"],
        manifest["tools"],
    )
    if recipe.digest != manifest["recipe_sha256"]:
        raise BuildError(f"{directory}: the recipe was edited")
    return Build(directory, manifest)


def make(recipe: Recipe, workspace: Path, write: Callable[[Path], dict[str, Any]]) -> Build:
    """Reuse the finished build of this recipe, or let `write` fill a new directory."""
    target = recipe.folder(workspace)
    if (target / MANIFEST).exists():
        try:
            return load(target)
        except BuildError:
            shutil.rmtree(target)  # damaged; the recipe can make it again
    partial = target.with_name(f".{target.name}.partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    facts = write(partial)
    files = inventory(partial)
    if not files:
        raise BuildError(f"{recipe.artifact}: nothing was written")
    manifest = {
        "artifact": recipe.artifact,
        "precision": recipe.precision,
        "recipe_sha256": recipe.digest,
        "parents": dict(recipe.parents),
        "settings": dict(recipe.settings),
        "tools": dict(recipe.tools),
        "sha256": stable_hash(files),
        "bytes": sum(entry["bytes"] for entry in files.values()),
        "files": files,
        "facts": facts,
    }
    (partial / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", "utf-8")
    partial.replace(target)
    return Build(target, manifest)


@contextmanager
def measured(facts: dict[str, Any]) -> Iterator[None]:
    """Seconds and peak memory of a step. Child processes count, because converters are some."""
    started = time.perf_counter()
    try:
        import torch

        gpu = torch.cuda.is_available()
    except ImportError:
        gpu = False
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    yield
    peaks = (
        resource.getrusage(who).ru_maxrss
        for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
    )
    facts["seconds"] = round(time.perf_counter() - started, 1)
    facts["peak_host_bytes"] = max(peaks) * 1024
    if gpu:
        facts["peak_gpu_bytes"] = torch.cuda.max_memory_reserved()


def require_disk(directory: Path, needed: int) -> None:
    """Stop before a build fills the disk and leaves half a model behind."""
    directory.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(directory).free
    if free < needed:
        raise BuildError(f"{directory} has {free / 1e9:.1f} GB free, {needed / 1e9:.1f} are needed")
