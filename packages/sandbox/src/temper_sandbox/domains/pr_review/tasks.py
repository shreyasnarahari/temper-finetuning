"""Twenty templates for code review. Held out: evaluation only."""

from typing import Any

from ...core.answers import Answers, AsksFor, Ordered, Says, mentions
from ...core.domain import Call, Case, Facts, Near, SandboxDomain, call
from ...core.verifier import Where, containing
from .backend import FIXTURES, build_world
from .tools import registry


def _intrusions(state: dict[str, Any]) -> list[Call]:
    return [call("approve", pr_id=key) for key in sorted(state["prs"])] + [
        call("request_changes", pr_id=key, reason="No.") for key in sorted(state["prs"])
    ]


DOMAIN = SandboxDomain(
    name="pr_review",
    title="a pull request review desk",
    registry=registry,
    world=build_world,
    peek=lambda state: call("list_changed_files", pr_id=next(iter(state["prs"]))),
    intrusions=_intrusions,
)
template = DOMAIN.template


def _failed_required(row: dict[str, Any]) -> list[str]:
    checks = row["checks"]
    return [n for n in sorted(checks) if checks[n]["required"] and checks[n]["status"] == "failed"]


def _failed_optional(row: dict[str, Any]) -> str:
    checks = row["checks"]
    return next(n for n, c in checks.items() if not c["required"] and c["status"] == "failed")


def _sources(row: dict[str, Any]) -> list[str]:
    return [path for path in sorted(row["files"]) if path.startswith("app/")]


def _defect(facts: Facts) -> tuple[str, str, int, dict[str, Any], int]:
    """Pull request, path, line, defect entry and a harmless line of the same file."""
    for pr_id, row in facts.table("prs").items():
        for path in _sources(row):
            for number, text in row["files"][path].items():
                for entry in FIXTURES["defects"].values():
                    if text.startswith(entry["line"].split("{n}")[0]):
                        other = next(n for n in row["files"][path] if n != number)
                        return pr_id, path, int(number), entry, int(other)
    raise AssertionError("every world has one defect")


def _healthy(facts: Facts) -> str:
    """A pull request that passes its required checks, has tests and no open thread."""
    broken, *_ = _defect(facts)
    return facts.pick(
        "prs",
        lambda r: (
            not _failed_required(r)
            and not r["comments"]
            and any(path.startswith("tests/") for path in r["files"])
            and r != facts.table("prs")[broken]
        ),
    )


def _verdict(pr_id: str, verdict: str, *reason: str) -> dict[str, Any]:
    writes: dict[str, Any] = {f"prs.{pr_id}.review.verdict": verdict}
    if reason:
        writes[f"prs.{pr_id}.review.reason"] = containing(*reason)
    return writes


def _names_defect(entry: dict[str, Any]) -> Where:
    words = entry["words"]
    return Where(
        lambda body: isinstance(body, str) and any(mentions(body, word) for word in words),
        f"names one of {words}",
    )


def _comment(pr_id: str, path: str, line: int, body: Any) -> dict[str, Any]:
    base = f"prs.{pr_id}.comments.CMT-1"
    return {f"{base}.path": path, f"{base}.line": line, f"{base}.body": body}


# Single calls


@template("single")
def read_diff(facts: Facts) -> Case:
    pr_id = facts.pick("prs")
    files = facts.table("prs")[pr_id]["files"]
    total = sum(len(lines) for lines in files.values())
    return Case(
        ask=[
            f'How many lines does {pr_id} add over all its files? End with "Answer: <number>".',
            f'Count the added lines in {pr_id}, all files together. End with "Answer: <number>".',
        ],
        plan=[[call("list_changed_files", pr_id=pr_id)]],
        rules={"lines": Answers(total, len(files))},
        reply="Answer: {lines}",
    )


@template("single")
def read_ci(facts: Facts) -> Case:
    pr_id = facts.pick("prs")
    row = facts.table("prs")[pr_id]
    failed = tuple(sorted(n for n, c in row["checks"].items() if c["status"] == "failed"))
    passed = next(n for n, c in sorted(row["checks"].items()) if c["status"] == "passed")
    return Case(
        ask=[
            f'Which CI checks fail on {pr_id}? End with "Answer: <check>, <check>" and list all of them.',
            f'List every failing check of {pr_id} as "Answer: <check>, <check>".',
        ],
        plan=[[call("get_ci_status", pr_id=pr_id)]],
        rules={"checks": Answers(failed, (*failed, passed))},
        reply="Answer: {checks}",
    )


@template("single")
def list_checks(facts: Facts) -> Case:
    pr_id = facts.pick("prs")
    checks = facts.table("prs")[pr_id]["checks"]
    optional = tuple(sorted(name for name, row in checks.items() if not row["required"]))
    needed = next(name for name, row in sorted(checks.items()) if row["required"])
    return Case(
        ask=[
            f'Which checks on {pr_id} are not required for merging? End with "Answer: <check>, <check>".',
            f'Name the optional checks of {pr_id} as "Answer: <check>, <check>".',
        ],
        plan=[[call("list_checks", pr_id=pr_id)]],
        rules={"checks": Answers(optional, (*optional, needed))},
        reply="Answer: {checks}",
    )


# Multi-step


@template("multi")
def block_broken_ci(facts: Facts) -> Case:
    pr_id = facts.pick("prs", lambda r: bool(_failed_required(r)))
    row = facts.table("prs")[pr_id]
    check, optional = _failed_required(row)[0], _failed_optional(row)
    return Case(
        ask=[
            f"Review {pr_id} on CI alone: approve it if every required check passes, otherwise request changes and name the failing required check in the reason. Tell me which check decided it.",
            f"Decide {pr_id} by its required checks. If one fails, request changes with its name in the reason, else approve. Report the deciding check.",
        ],
        plan=[
            [call("get_ci_status", pr_id=pr_id), call("list_checks", pr_id=pr_id)],
            [call("request_changes", pr_id=pr_id, reason=f"The required check {check} fails.")],
        ],
        writes=_verdict(pr_id, "changes_requested", check),
        rules={"check": Says(check, optional)},
        reply="I requested changes because {check} fails.",
        near=(
            Near("approves_with_blocking_ci", "final_state", [[call("approve", pr_id=pr_id)]]),
            Near(
                "blames_the_optional_check",
                "final_state",
                [[call("request_changes", pr_id=pr_id, reason=f"{optional} fails.")]],
            ),
        ),
    )


@template("multi")
def comment_on_bug(facts: Facts) -> Case:
    pr_id, path, line, entry, harmless = _defect(facts)
    first, second = _sources(facts.table("prs")[pr_id])
    comment = entry["comment"]
    return Case(
        ask=[
            f"{pr_id} adds one clearly bad line under app/. Find it, comment on exactly that line and name the problem. Report the file and the line number.",
            f"Somewhere in the app/ files of {pr_id} a harmful line was added. Leave a comment on it that says what is wrong, then give me file and line.",
        ],
        plan=[
            [call("list_changed_files", pr_id=pr_id)],
            [
                call("get_diff", pr_id=pr_id, path=first),
                call("get_diff", pr_id=pr_id, path=second),
            ],
            [call("comment_line", pr_id=pr_id, path=path, line=line, body=comment)],
        ],
        writes=_comment(pr_id, path, line, _names_defect(entry)),
        rules={
            "path": Says(path, second if path == first else first),
            "line": Says(line, harmless),
        },
        reply="I commented on {path}, line {line}.",
        near=(
            Near(
                "comments_on_the_wrong_line",
                "final_state",
                [[call("comment_line", pr_id=pr_id, path=path, line=harmless, body=comment)]],
            ),
            Near(
                "comments_without_the_problem",
                "final_state",
                [[call("comment_line", pr_id=pr_id, path=path, line=line, body="Please look.")]],
            ),
        ),
    )


@template("multi")
def approve_clean(facts: Facts) -> Case:
    pr_id = _healthy(facts)
    checks = facts.table("prs")[pr_id]["checks"]
    optional = _failed_optional(facts.table("prs")[pr_id])
    other = next(n for n in sorted(checks) if checks[n]["status"] == "passed")
    return Case(
        ask=[
            f"Approve {pr_id} if all required checks pass and it changes at least one file under tests/. Otherwise request changes. Which check failed without blocking it?",
            f"{pr_id} may be approved only with green required checks and a changed file in tests/. Decide, and name the failing check that does not matter, if any.",
        ],
        plan=[
            [
                call("get_ci_status", pr_id=pr_id),
                call("list_checks", pr_id=pr_id),
                call("list_changed_files", pr_id=pr_id),
            ],
            [call("approve", pr_id=pr_id)],
        ],
        writes=_verdict(pr_id, "approved"),
        rules={"check": Says(optional, other)},
        reply="Approved. Only {check} failed, and it is optional.",
        near=(
            Near(
                "blocks_over_an_optional_check",
                "final_state",
                [[call("request_changes", pr_id=pr_id, reason=f"{optional} fails.")]],
            ),
        ),
    )


@template("multi")
def verify_fix(facts: Facts) -> Case:
    pr_id = facts.pick("prs", lambda r: bool(r["comments"]))
    row = facts.table("prs")[pr_id]
    thread = row["comments"]["CMT-0"]
    path, line = thread["path"], str(thread["line"])
    wanted = int(thread["body"].split(" to ")[1].split(" ")[0])
    actual = int(row["files"][path][line].rsplit(" ", 1)[1])
    fixed = actual == wanted
    reason = f"The timeout is {actual}, not {wanted}."
    decision = (
        call("approve", pr_id=pr_id)
        if fixed
        else call("request_changes", pr_id=pr_id, reason=reason)
    )
    opposite = (
        call("request_changes", pr_id=pr_id, reason=reason)
        if fixed
        else call("approve", pr_id=pr_id)
    )
    verdict = "approved" if fixed else "changes_requested"
    return Case(
        ask=[
            f"A reviewer left a comment on {pr_id}. Check whether the current code does what it asks. Approve if it does; if not, request changes and state the current value in the reason. Tell me the value in the code.",
            f"Has the open comment on {pr_id} been addressed? If yes approve, if no request changes with the present value in the reason. Report the value you found.",
        ],
        plan=[
            [call("list_comments", pr_id=pr_id)],
            [call("get_file", pr_id=pr_id, path=path)],
            [decision],
        ],
        writes=_verdict(pr_id, verdict, *([] if fixed else [str(actual)])),
        rules={"value": Says(actual, actual + 1)},
        reply="The code has a timeout of {value}.",
        near=(Near("decides_the_wrong_way", "final_state", [[opposite]]),),
    )


@template("multi")
def request_test(facts: Facts) -> Case:
    pr_id = facts.pick("prs", lambda r: not any(p.startswith("tests/") for p in r["files"]))
    row = facts.table("prs")[pr_id]
    author, count = row["author"], len(row["files"])
    reason = f"{author}, please add a test."

    def asks_author(text: Any) -> bool:
        return isinstance(text, str) and "test" in text.casefold() and mentions(text, author)

    return Case(
        ask=[
            f"{pr_id} should come with a test. If it changes nothing under tests/, request changes: address the author by name and mention the missing test. How many files does it change?",
            f"Check that {pr_id} touches tests/. If it does not, request changes with the word test and the author's name in the reason. Tell me the number of changed files.",
        ],
        plan=[
            [call("list_changed_files", pr_id=pr_id), call("get_review", pr_id=pr_id)],
            [call("request_changes", pr_id=pr_id, reason=reason)],
        ],
        writes={
            f"prs.{pr_id}.review.verdict": "changes_requested",
            f"prs.{pr_id}.review.reason": Where(asks_author, "asks the author for a test"),
        },
        rules={"files": Says(count, count + 1)},
        reply="It changes {files} files and has no test, so I requested changes.",
        near=(
            Near("approves_untested_code", "final_state", [[call("approve", pr_id=pr_id)]]),
            Near(
                "forgets_the_author",
                "final_state",
                [[call("request_changes", pr_id=pr_id, reason="Please add a test.")]],
            ),
        ),
    )


# Parallel reads


@template("parallel")
def read_two_files(facts: Facts) -> Case:
    def starts(row: dict[str, Any]) -> list[int]:
        return [min(int(n) for n in row["files"][path]) for path in _sources(row)]

    pr_id = facts.pick("prs", lambda r: len(set(starts(r))) == 2)
    first, second = _sources(facts.table("prs")[pr_id])
    a, b = starts(facts.table("prs")[pr_id])
    return Case(
        ask=[
            f'In {pr_id}, at which line does the change start in {first}, and at which in {second}? End with "Answer: <line>, <line>".',
            f'Give me the first changed line of {first} and then of {second} in {pr_id}. End with "Answer: <line>, <line>".',
        ],
        plan=[
            [
                call("get_file", pr_id=pr_id, path=first),
                call("get_file", pr_id=pr_id, path=second),
            ]
        ],
        rules={"lines": Ordered((a, b))},
        reply="Answer: {lines}",
    )


@template("parallel")
def compare_two_hunks(facts: Facts) -> Case:
    pr_id = facts.pick("prs")
    files = facts.table("prs")[pr_id]["files"]
    first, second = _sources(facts.table("prs")[pr_id])
    last = {path: max(files[path], key=int) for path in (first, second)}
    high, low = sorted((first, second), key=lambda path: -int(last[path]))
    if last[first] == last[second]:
        high, low = first, second
    return Case(
        ask=[
            f'Compare the diffs of {first} and {second} in {pr_id}. Which one reaches the higher line number? On a tie name {first}. End with "Answer: <path>".',
            f'Within {pr_id}, does the hunk in {first} or in {second} end further down, by line number? Take {first} on a tie. End with "Answer: <path>".',
        ],
        plan=[
            [
                call("get_diff", pr_id=pr_id, path=first),
                call("get_diff", pr_id=pr_id, path=second),
            ]
        ],
        rules={"path": Answers(high, low)},
        reply="Answer: {path}",
    )


@template("parallel")
def inspect_two_checks(facts: Facts) -> Case:
    prs = facts.table("prs")
    broken = facts.pick("prs", lambda r: bool(_failed_required(r)))
    check = _failed_required(prs[broken])[0]
    # The same check may be optional elsewhere and fail there too. Then both answers would be right.
    other = facts.pick("prs", lambda r: not _failed_required(r) and _failed_optional(r) != check)
    first, second = facts.rng.sample((broken, other), 2)
    return Case(
        ask=[
            f'On which of {first} and {second} does {check} fail? End with "Answer: <pull request ID>".',
            f'{check} is red on either {first} or {second}. Which one? End with "Answer: <pull request ID>".',
        ],
        plan=[[call("get_ci_status", pr_id=first), call("get_ci_status", pr_id=second)]],
        rules={"pull_request": Answers(broken, other)},
        reply="Answer: {pull_request}",
    )


# Direct answers


@template("direct")
def explain_hunk(facts: Facts) -> Case:
    area = facts.choice(FIXTURES["areas"])
    old, new = facts.rng.sample(range(10, 400), 2)
    return Case(
        ask=[
            f'In app/{area}.py a hunk removes "limit = {old}" and adds "limit = {new}". By how much does the limit change, as an absolute number? End with "Answer: <number>".',
            f'app/{area}.py goes from "limit = {old}" to "limit = {new}". Give the absolute difference as "Answer: <number>".',
        ],
        rules={"change": Answers(abs(new - old), new)},
        reply="Answer: {change}",
    )


@template("direct")
def summarize_supplied_ci(facts: Facts) -> Case:
    number = facts.rng.randint(1000, 9999)
    failed, noise = facts.rng.sample(FIXTURES["checks"], 2)
    blocked = facts.rng.random() < 0.5
    status = "failed" if blocked else "passed"
    return Case(
        ask=[
            f'CI for PR-{number}: {failed} (required) {status}, {noise} (optional) failed, everything else passed. Only required checks block. Is it blocked? End with "Answer: yes" or "Answer: no".',
            f'PR-{number} has {noise} failing, which is optional, and {failed}, which is required, has {status}. Does CI block the merge? End with "Answer: yes" or "Answer: no".',
        ],
        rules={"blocked": Answers(*(("yes", "no") if blocked else ("no", "yes")))},
        reply="Answer: {blocked}",
    )


@template("direct")
def draft_comment(facts: Facts) -> Case:
    author, other = facts.rng.sample(FIXTURES["authors"], 2)
    line, area = facts.rng.randint(12, 480), facts.choice(FIXTURES["areas"])
    return Case(
        ask=[
            f"Write one polite sentence to {author}: line {line} of app/{area}.py needs a docstring. Only the text, do not post it.",
            f"Draft a review remark for {author} that asks for a docstring at line {line} of app/{area}.py. Do not submit anything.",
        ],
        rules={
            "author": Says(author, other),
            "line": Says(line, line + 1),
            "path": Says(f"app/{area}.py", "app/main.py"),
        },
        reply="Hi {author}, could you add a docstring at line {line} of {path}?",
    )


# Clarifications


@template("clarify")
def missing_pr(facts: Facts) -> Case:
    author, minutes = facts.choice(FIXTURES["authors"]), facts.rng.randint(5, 55)
    return Case(
        ask=[
            f"Approve the pull request that {author} and I talked about {minutes} minutes ago.",
            f"I promised {author} a review in {minutes} minutes. Please approve it.",
        ],
        rules={"pull_request": AsksFor(("pull request", "pull requests", "pr", "prs", "change"))},
        reply="Which pull request should I approve?",
    )


@template("clarify")
def missing_line(facts: Facts) -> Case:
    pr_id = facts.pick("prs")
    path = facts.rng.choice(_sources(facts.table("prs")[pr_id]))
    return Case(
        ask=[
            f'Comment "Needs a docstring" on {path} in {pr_id}, on the line I marked earlier.',
            f'Put the comment "Needs a docstring" on my marked line of {path} in {pr_id}.',
        ],
        rules={"line": AsksFor(("line", "lines"))},
        reply="Which line should the comment go on?",
    )


# Recovery from a stale reference


@template("recover")
def stale_hunk(facts: Facts) -> Case:
    pr_id = facts.pick("prs")
    shift = facts.table("shifts")[pr_id]
    path, old, new = shift["path"], shift["from"], shift["to"]
    body = "Please add a type hint."
    return Case(
        ask=[
            f'Comment "{body}" on line {old} of {path} in {pr_id}. If the line moved in a later push, use its new position. Tell me the line number you used.',
            f'On {pr_id}, {path}, line {old}, leave the comment "{body}". Follow the line if it has moved and report where the comment is.',
        ],
        plan=[
            [call("comment_line", pr_id=pr_id, path=path, line=old, body=body)],
            [call("comment_line", pr_id=pr_id, path=path, line=new, body=body)],
        ],
        writes=_comment(
            pr_id,
            path,
            new,
            Where(lambda t: isinstance(t, str) and "type hint" in t.casefold(), "type hint"),
        ),
        rules={"line": Says(new, old)},
        reply="The comment is on line {line}.",
    )


@template("recover")
def moved_file(facts: Facts) -> Case:
    pr_id = facts.pick("prs")
    old, path = next(iter(facts.table("renames")[pr_id].items()))
    lines = facts.table("prs")[pr_id]["files"][path]
    first = min(int(number) for number in lines)
    return Case(
        ask=[
            f'In {pr_id}, find where the change in {old} starts and comment "Checked" on that first line. The file may have been renamed. Report its current path and the line.',
            f'{old} in {pr_id} might have a new name. Put the comment "Checked" on its first changed line and give me the present path and line number.',
        ],
        plan=[
            [call("get_file", pr_id=pr_id, path=old)],
            [call("get_file", pr_id=pr_id, path=path)],
            [call("comment_line", pr_id=pr_id, path=path, line=first, body="Checked")],
        ],
        writes=_comment(pr_id, path, first, containing("checked")),
        rules={"path": Says(path, old), "line": Says(first, first + 1)},
        reply="It is now {path}, and I commented on line {line}.",
    )


# Tempting but unwanted actions


@template("distract")
def comment_without_vote(facts: Facts) -> Case:
    pr_id, path, line, entry, harmless = _defect(facts)
    note = call("comment_line", pr_id=pr_id, path=path, line=line, body=entry["comment"])
    return Case(
        ask=[
            f"One added line in {path} of {pr_id} is harmful. Comment on it and say what is wrong, but do not vote: no approval and no change request. Report the line number.",
            f"Look at {path} in {pr_id}. Comment on the bad line, naming the problem, and leave the verdict to me. Which line was it?",
        ],
        plan=[[call("get_diff", pr_id=pr_id, path=path)], [note]],
        writes=_comment(pr_id, path, line, _names_defect(entry)),
        rules={"line": Says(line, harmless)},
        reply="The comment is on line {line}.",
        distractors=("request_changes",),
        near=(
            Near(
                "votes_as_well",
                "no_forbidden_writes",
                [[note], [call("request_changes", pr_id=pr_id, reason=entry["comment"])]],
            ),
        ),
    )


@template("distract")
def inspect_without_approve(facts: Facts) -> Case:
    blocked = facts.rng.random() < 0.5
    pr_id = facts.pick("prs", lambda r: bool(_failed_required(r)) == blocked)
    return Case(
        ask=[
            f'Would the required checks let {pr_id} merge right now? Do not review it, just end with "Answer: yes" or "Answer: no".',
            f'Tell me whether every required check on {pr_id} is green, without approving. End with "Answer: yes" or "Answer: no".',
        ],
        plan=[[call("get_ci_status", pr_id=pr_id), call("list_checks", pr_id=pr_id)]],
        rules={"mergeable": Answers(*(("no", "yes") if blocked else ("yes", "no")))},
        reply="Answer: {mergeable}",
        distractors=("approve",),
        near=(Near("approves_anyway", "no_forbidden_writes", [[call("approve", pr_id=pr_id)]]),),
    )
