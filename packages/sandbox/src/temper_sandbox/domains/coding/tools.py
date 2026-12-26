"""Ten operations on a virtual repository. Tests are predicates over the source text."""

import difflib
from typing import Any

from ...core.errors import ToolError
from ...core.state import World
from ...core.tool import ToolRegistry
from .schemas import FileContent, FileRef, NoArgs, OptionalFile, Patch, Search, TestRef
from .verifier import failure

registry = ToolRegistry("coding")


def _read(world: World, path: str) -> str:
    files = world.state["files"]
    if path in files:
        return files[path]
    moved = world.state["moved"].get(path)
    if moved is not None:
        raise ToolError("gone", field="path", moved_to=moved)
    raise ToolError("not_found", field="path")


def _result(world: World, test: str) -> str | None:
    check = world.state["checks"][test]
    return failure(check, world.state["files"].get(check["path"]))


@registry.tool()
def list_files(world: World, args: NoArgs) -> Any:
    """List every file path in the repository."""
    return sorted(world.state["files"])


@registry.tool()
def read_file(world: World, args: FileRef) -> Any:
    """Read a whole file."""
    return {"path": args.path, "content": _read(world, args.path)}


@registry.tool()
def search_code(world: World, args: Search) -> Any:
    """Find lines that contain a text, with their file and line number."""
    return [
        {"path": path, "line": number, "text": line}
        for path, content in sorted(world.state["files"].items())
        for number, line in enumerate(content.splitlines(), start=1)
        if args.text in line
    ]


@registry.tool(mutates=True)
def write_file(world: World, args: FileContent) -> Any:
    """Replace a file's content, or create the file."""
    world.state["files"][args.path] = args.content
    return {"path": args.path, "bytes": len(args.content.encode("utf-8"))}


@registry.tool(mutates=True)
def apply_patch(world: World, args: Patch) -> Any:
    """Replace one piece of text in a file. The old text must occur exactly once."""
    content = _read(world, args.path)
    count = content.count(args.old)
    if count != 1:
        reason = "old_text_not_found" if count == 0 else "old_text_not_unique"
        raise ToolError("conflict", field="old", reason=reason)
    world.state["files"][args.path] = content.replace(args.old, args.new)
    return {"path": args.path, "replaced": 1}


@registry.tool()
def run_tests(world: World, args: NoArgs) -> Any:
    """Run every test and report which pass and which fail."""
    results = {test: _result(world, test) for test in sorted(world.state["checks"])}
    return {
        "passed": [test for test, message in results.items() if message is None],
        "failed": [test for test, message in results.items() if message is not None],
    }


@registry.tool()
def get_diff(world: World, args: OptionalFile) -> Any:
    """Show uncommitted changes as a unified diff, for one file or for all."""
    if args.path is not None:
        _read(world, args.path)
    files, originals = world.state["files"], world.state["originals"]
    paths = [args.path] if args.path is not None else sorted(files.keys() | originals.keys())
    lines: list[str] = []
    for path in paths:
        before = originals.get(path, "").splitlines()
        after = files.get(path, "").splitlines()
        lines += difflib.unified_diff(before, after, f"a/{path}", f"b/{path}", lineterm="", n=0)
    return {"diff": "\n".join(lines)}


@registry.tool()
def list_tests(world: World, args: NoArgs) -> Any:
    """List the tests and the source file each one covers."""
    checks = world.state["checks"]
    return [{"test": test, "covers": checks[test]["path"]} for test in sorted(checks)]


@registry.tool()
def get_test_result(world: World, args: TestRef) -> Any:
    """Run one test and show why it fails."""
    if args.test not in world.state["checks"]:
        raise ToolError("not_found", field="test")
    message = _result(world, args.test)
    return {
        "test": args.test,
        "covers": world.state["checks"][args.test]["path"],
        "status": "failed" if message else "passed",
        "message": message or "",
    }


@registry.tool(mutates=True)
def revert_file(world: World, args: FileRef) -> Any:
    """Discard uncommitted changes to a file."""
    _read(world, args.path)
    originals = world.state["originals"]
    if args.path not in originals:
        raise ToolError("precondition_failed", field="path", reason="file_was_never_committed")
    world.state["files"][args.path] = originals[args.path]
    return {"path": args.path, "reverted": True}
