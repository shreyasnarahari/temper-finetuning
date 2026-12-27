"""Stage, tag and publish finished builds. Every step can be repeated after an interruption.

    python packages/export/publish.py stage --directory outputs/export/e4-q4/<recipe>
    python packages/export/publish.py tag --artifact e4-q4 --release temper-v0.1
    python packages/export/publish.py upload --artifact e4-q4 --release temper-v0.1 \
        --repository <namespace>/<name> --confirm

Staging goes to the private checkpoint repository. `upload` needs a repository that the owner has
created: this script never creates one and never changes who can see it.
"""

import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import typer
import yaml
from artifacts import MANIFEST, Build, BuildError, file_sha256, load
from register import STAGED
from temper_cloud.redact import Redactor
from temper_engine.remote import BranchStore, HubStore, LocalStore, StoreError

CARD = "README.md"
# Only these are ever uploaded. Anything else in a build directory stops the upload.
ALLOWED = re.compile(
    r"^(config|generation_config|tokenizer|tokenizer_config|special_tokens_map|processor_config"
    r"|preprocessor_config|tekken|temper)\.json$"
    r"|^chat_template\.jinja$|^README\.md$|^model\.safetensors\.index\.json$"
    r"|^model(-\d{5}-of-\d{5})?\.safetensors$|^[a-z0-9]+-[a-z0-9]+\.gguf$"
)
WEIGHTS = (".safetensors", ".gguf")
PRIVATE = re.compile(
    r"(?:/home/|/mnt/|/root/|/tmp/|outputs/)\S+|docs/results/m\d/reviews|optimizer\.pt|trainer_state"
    r"|<think>|\btemper-(?:ckpt|data)\b"
)
Hits = Callable[[str], list[str]]


def evaluation_hits(root: Path) -> Hits:
    """Finds text of evaluation tasks and benchmarks. Cards and configs must not quote them."""
    from temper_engine.overlap import load_evaluation
    from temper_sandbox.core.identity import sandbox_hash
    from temper_sandbox.core.records import Message

    index = load_evaluation(root, Path("configs/eval/suites.yaml"), sandbox_hash())
    return lambda text: [
        f"{hit.source} {hit.identifier}" for hit in index.hits([Message(role="user", content=text)])
    ]


# vLLM uses Ministral's native vocabulary in addition to the training tokenizer.
TEKKEN_SHA256 = "600bb27946565481ecf51ba8aee252e49b9a68507866080ac9c30185bb312843"


def vocabulary_hashes(name: str) -> set[str]:
    if name == "tekken.json":
        return {TEKKEN_SHA256}
    path = Path(__file__).resolve().parents[2] / "configs/train/families.yaml"
    families = yaml.safe_load(path.read_text("utf-8"))
    return {family["files"][name] for family in families.values() if family["parser"]}


def scan(directory: Path, hits: Hits = lambda text: []) -> list[str]:
    """Everything in a directory that must not leave this project."""
    found = []
    for path in sorted(directory.rglob("*")):
        name = path.relative_to(directory).as_posix()
        if not path.is_file():
            continue
        if not ALLOWED.match(name):
            found.append(f"{name} is not a file that we publish")
            continue
        if name.endswith(WEIGHTS):
            continue
        if name in ("tokenizer.json", "tekken.json"):
            # Vocabulary entries like "Authorization" resemble headers. Trust only exact copies.
            if file_sha256(path) not in vocabulary_hashes(name):
                found.append(f"{name} does not match a pinned vocabulary")
            continue
        text = path.read_text("utf-8")
        if Redactor().text(text) != text:
            found.append(f"{name} contains something shaped like a credential")
        if match := PRIVATE.search(text):
            found.append(f"{name} mentions {match[0][:60]}")
        if name == CARD and (overlap := hits(text)):
            found.append(f"{name} quotes evaluation text from {overlap[0]}")
    return found


# Staging


def open_staging(repository: str, artifact: str) -> BranchStore:
    if local := os.environ.get("TEMPER_STORE_DIR"):
        return LocalStore(Path(local), f"export-{artifact}")
    store = HubStore(repository, f"export/{artifact}")
    store.require_private()
    return store


def staged_sha256(store: BranchStore, revision: str | None) -> str | None:
    """What a revision holds, according to its own manifest."""
    if revision is None or MANIFEST not in store.list_files("", revision):
        return None
    return json.loads(store.read_bytes(MANIFEST, revision))["sha256"]


def load_download(directory: Path) -> Build:
    """Strip only the Hub's control files before enforcing the exact payload inventory."""
    (directory / ".gitattributes").unlink(missing_ok=True)
    metadata = directory / ".cache/huggingface"
    if metadata.is_dir():
        shutil.rmtree(metadata)
    return load(directory)


def verify(store: BranchStore, revision: str, sha256: str) -> dict[str, Any]:
    """Download into an empty directory and check every file, like a stranger would."""
    with tempfile.TemporaryDirectory(prefix="temper-verify-") as scratch:
        store.download("", Path(scratch), revision)
        found = load_download(Path(scratch))
        if found.sha256 != sha256:
            raise BuildError(f"{revision} holds {found.sha256}, not {sha256}")
        return found.manifest


def upload(build: Build, store: BranchStore, message: str) -> str:
    """One commit with exactly the files of this build, checked in a fresh download.

    Repeating it finds the earlier commit again, so a lost reply makes no second one. A damaged
    commit is replaced.
    """
    head = store.head()
    names = {name: build.directory / name for name in (*build.manifest["files"], MANIFEST)}
    if head is not None and staged_sha256(store, head) == build.sha256:
        try:
            manifest = verify(store, head, build.sha256)
            if manifest["recipe_sha256"] == build.manifest["recipe_sha256"]:
                return head
        except BuildError:
            pass
    stale = [p for p in store.list_files("", head) if p not in names and p != ".gitattributes"]
    revision = store.commit(names, message, head, delete=stale if head else ())
    verify(store, revision, build.sha256)
    return revision


def stage(build: Build, repository: str, hits: Hits) -> dict[str, Any]:
    if found := scan(build.directory, hits):
        raise BuildError("; ".join(found[:5]))
    artifact = build.manifest["artifact"]
    store = open_staging(repository, artifact)
    revision = upload(build, store, f"stage {artifact} {build.sha256[:12]}")
    manifest = json.loads(store.read_bytes(MANIFEST, revision))
    return staged_pin(manifest, repository, revision)


def staged_pin(manifest: Mapping[str, Any], repository: str, revision: str) -> dict[str, Any]:
    return {
        "status": "staged",
        "repository": repository,
        "revision": revision,
        "sha256": manifest["sha256"],
        "bytes": manifest["bytes"],
        "recipe_sha256": manifest["recipe_sha256"],
        "parent_sha256": manifest["parents"],
        "lineage": manifest["settings"].get("lineage"),
        "tools": manifest["tools"],
        "facts": manifest["facts"],
    }


def record(path: Path, artifact: str, pin: Mapping[str, Any]) -> None:
    document = json.loads(path.read_text("utf-8")) if path.exists() else {}
    document[artifact] = dict(pin)
    partial = path.with_name(f".{path.name}")
    partial.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", "utf-8")
    partial.replace(path)


# Tags


def tag(store: BranchStore, name: str, revision: str, sha256: str) -> str:
    """Name a verified revision. A name that already stands for other bytes is never moved."""
    existing = store.pinned(name)
    if existing is None:
        verify(store, revision, sha256)
        store.pin(name, revision)
        return "tagged"
    if staged_sha256(store, existing) == sha256:
        verify(store, existing, sha256)
        return "already tagged"
    raise BuildError(
        f"{name} already names {existing}, which holds other files; release this one under a "
        "corrected version, and mark the old one as superseded"
    )


def publish(
    build: Build, repository: str, name: str, hits: Hits, store: BranchStore
) -> dict[str, str]:
    """Upload a build with its card to the repository that readers will use."""
    if not (build.directory / CARD).exists():
        raise BuildError(f"{build.directory} has no {CARD}; cards.py writes it")
    if found := scan(build.directory, hits):
        raise BuildError("; ".join(found[:5]))
    # A retry of a tagged release must leave main alone, even if it has since advanced.
    revision = store.pinned(name)
    if revision is None:
        revision = upload(build, store, name)
    state = tag(store, name, revision, build.sha256)
    return {"repository": repository, "revision": revision, "tag": name, "state": state}


app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False, help=__doc__)
Artifact = typer.Option(..., "--artifact")
ReleaseName = typer.Option(..., "--release", help="Such as temper-v0.1.")


def _guard(action: Callable[[], dict[str, Any]]) -> None:
    try:
        typer.echo(json.dumps(action()))
    except (BuildError, StoreError, OSError) as error:
        typer.echo(f"error: {Redactor().text(str(error))}", err=True)
        raise typer.Exit(2) from None


def _pins() -> dict[str, Any]:
    return json.loads(STAGED.read_text("utf-8"))


@app.command("stage")
def stage_command(
    directory: Path = typer.Option(..., help="A finished build."),
    repository: str = typer.Option(..., envvar="TEMPER_CKPT_REPO", help="Private repository."),
) -> None:
    """Upload a build to the private repository and pin it in configs/export/staged.json."""

    def run() -> dict[str, Any]:
        build = load(directory)
        pin = stage(build, repository, evaluation_hits(Path.cwd()))
        record(STAGED, build.manifest["artifact"], pin)
        return {"artifact": build.manifest["artifact"], "revision": pin["revision"]}

    _guard(run)


@app.command("record")
def record_command(
    pins: Path = typer.Argument(..., help="staged.json from the records of a finished job."),
) -> None:
    """Copy the pins of a remote job into configs/export/staged.json, after checking each one."""

    def run() -> dict[str, Any]:
        found = json.loads(pins.read_text("utf-8"))
        for artifact, pin in found.items():
            store = open_staging(pin["repository"], artifact)
            manifest = verify(store, pin["revision"], pin["sha256"])
            expected = staged_pin(manifest, pin["repository"], pin["revision"])
            if manifest["artifact"] != artifact or expected != pin:
                raise BuildError(f"{artifact} pin differs from the staged manifest")
            record(STAGED, artifact, expected)
        return {"recorded": sorted(found)}

    _guard(run)


@app.command("tag")
def tag_command(artifact: str = Artifact, release: str = ReleaseName) -> None:
    """Check the staged revision once more in a fresh download, then give it its release name."""

    def run() -> dict[str, Any]:
        pin = _pins().get(artifact)
        if pin is None:
            raise BuildError(f"{artifact} is not staged")
        store = open_staging(pin["repository"], artifact)
        name = f"{release}-{artifact}"
        state = tag(store, name, pin["revision"], pin["sha256"])
        return {"tag": name, "revision": pin["revision"], "state": state}

    _guard(run)


@app.command("upload")
def upload_command(
    artifact: str = Artifact,
    release: str = ReleaseName,
    directory: Path = typer.Option(..., help="The staged build, with its card."),
    repository: str = typer.Option(..., help="An existing repository of the owner."),
    confirm: bool = typer.Option(False, "--confirm", help="Readers may see this at once."),
) -> None:
    """Upload a tagged build with its card to the repository that readers use."""

    def run() -> dict[str, Any]:
        pin = _pins().get(artifact)
        if (
            pin is None
            or open_staging(pin["repository"], artifact).pinned(f"{release}-{artifact}")
            != pin["revision"]
        ):
            raise BuildError(f"{artifact} is not tagged as part of {release}")
        build = load(directory)
        if build.manifest["parents"].get(artifact) != pin["sha256"]:
            raise BuildError(f"{directory} was not made from the staged {artifact}")
        if not confirm:
            raise BuildError(f"pass --confirm to upload {artifact} to {repository}")
        store = HubStore(repository, "main")
        return publish(build, repository, release, evaluation_hits(Path.cwd()), store)

    _guard(run)


if __name__ == "__main__":
    app()
