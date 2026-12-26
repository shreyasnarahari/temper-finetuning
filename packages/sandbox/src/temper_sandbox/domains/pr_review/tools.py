"""Ten operations for reviewing pull requests."""

from typing import Any

from ...core.errors import ToolError
from ...core.state import World
from ...core.tool import ToolRegistry
from .schemas import ChangeRequest, LineComment, PrFile, PrRef

registry = ToolRegistry("pr_review")


def _pr(world: World, pr_id: str) -> dict[str, Any]:
    row = world.state["prs"].get(pr_id)
    if row is None:
        raise ToolError("not_found", field="pr_id")
    return row


def _file(world: World, pr_id: str, path: str) -> dict[str, str]:
    files = _pr(world, pr_id)["files"]
    if path in files:
        return files[path]
    renamed = world.state["renames"][pr_id].get(path)
    if renamed is not None:
        raise ToolError("gone", field="path", renamed_to=renamed)
    raise ToolError("not_found", field="path")


@registry.tool()
def list_changed_files(world: World, args: PrRef) -> Any:
    """List the files a pull request changes, with the number of added lines."""
    files = _pr(world, args.pr_id)["files"]
    return [{"path": path, "added": len(files[path])} for path in sorted(files)]


@registry.tool()
def get_diff(world: World, args: PrFile) -> Any:
    """Get the added lines of one file, with their line numbers."""
    lines = _file(world, args.pr_id, args.path)
    numbered = [{"line": int(n), "text": f"+{lines[n]}"} for n in sorted(lines, key=int)]
    return {"pr_id": args.pr_id, "path": args.path, "added": numbered}


@registry.tool()
def get_file(world: World, args: PrFile) -> Any:
    """Read the changed region of a file as it is after the pull request."""
    lines = _file(world, args.pr_id, args.path)
    ordered = sorted(lines, key=int)
    return {
        "path": args.path,
        "first_line": int(ordered[0]),
        "content": "\n".join(lines[number] for number in ordered),
    }


@registry.tool()
def get_ci_status(world: World, args: PrRef) -> Any:
    """Get the result of every CI check."""
    checks = _pr(world, args.pr_id)["checks"]
    return [{"check": name, "status": checks[name]["status"]} for name in sorted(checks)]


@registry.tool()
def list_checks(world: World, args: PrRef) -> Any:
    """List CI checks and whether each one is required for merging."""
    checks = _pr(world, args.pr_id)["checks"]
    return [{"check": name, "required": checks[name]["required"]} for name in sorted(checks)]


@registry.tool()
def list_comments(world: World, args: PrRef) -> Any:
    """List the review comments on a pull request."""
    comments = _pr(world, args.pr_id)["comments"]
    return [{"comment_id": key, **row} for key, row in sorted(comments.items())]


@registry.tool(mutates=True)
def comment_line(world: World, args: LineComment) -> Any:
    """Comment on one added line."""
    lines = _file(world, args.pr_id, args.path)
    if str(args.line) not in lines:
        shift = world.state["shifts"][args.pr_id]
        if (args.path, args.line) == (shift["path"], shift["from"]):
            raise ToolError("gone", field="line", moved_to=shift["to"])
        raise ToolError("precondition_failed", field="line", reason="line_is_not_in_the_diff")
    comment_id = world.next_id("CMT")
    _pr(world, args.pr_id)["comments"][comment_id] = {
        "path": args.path,
        "line": args.line,
        "body": args.body,
    }
    return {"comment_id": comment_id}


@registry.tool(mutates=True)
def request_changes(world: World, args: ChangeRequest) -> Any:
    """Submit a review that blocks the pull request."""
    _pr(world, args.pr_id)["review"] = {"verdict": "changes_requested", "reason": args.reason}
    return {"pr_id": args.pr_id, "verdict": "changes_requested"}


@registry.tool(mutates=True)
def approve(world: World, args: PrRef) -> Any:
    """Submit a review that approves the pull request."""
    _pr(world, args.pr_id)["review"] = {"verdict": "approved", "reason": ""}
    return {"pr_id": args.pr_id, "verdict": "approved"}


@registry.tool()
def get_review(world: World, args: PrRef) -> Any:
    """Get the title, author and current review verdict of a pull request."""
    row = _pr(world, args.pr_id)
    return {
        "pr_id": args.pr_id,
        "title": row["title"],
        "author": row["author"],
        **row["review"],
    }
