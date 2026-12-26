"""Structural checks on source text. Submitted code is parsed, never executed."""

import ast
from typing import Any

FLIP = {ast.Lt: ast.Gt, ast.Gt: ast.Lt, ast.LtE: ast.GtE, ast.GtE: ast.LtE, ast.Eq: ast.Eq}


def parse(source: str) -> ast.Module | None:
    try:
        return ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _function(tree: ast.Module, name: str) -> ast.FunctionDef | None:
    return next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name), None)


def _number(node: ast.expr | None) -> int | float | None:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    return None


def _threshold(node: ast.expr, name: str) -> tuple[str, float] | None:
    """Reduce an integer comparison to ("lt", n) or ("ge", n), or ("eq", n).

    x <= 4, x < 5 and 5 > x all become ("lt", 5). not (x < 5) becomes ("ge", 5).
    """
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        if isinstance(node.operand, ast.Name) and node.operand.id == name:
            return ("eq", 0)
        inner = _threshold(node.operand, name)
        opposite = {"lt": "ge", "ge": "lt"}
        return (opposite[inner[0]], inner[1]) if inner and inner[0] in opposite else None
    if not (isinstance(node, ast.Compare) and len(node.ops) == 1):
        return None
    left, operator, right = node.left, type(node.ops[0]), node.comparators[0]
    if isinstance(right, ast.Name) and right.id == name:
        if operator not in FLIP:
            return None
        left, operator, right = right, FLIP[operator], left
    value = _number(right)
    if not (isinstance(left, ast.Name) and left.id == name) or value is None:
        return None
    return {
        ast.Lt: ("lt", value),
        ast.LtE: ("lt", value + 1),
        ast.GtE: ("ge", value),
        ast.Gt: ("ge", value + 1),
        ast.Eq: ("eq", value),
    }.get(operator)


def _statements(function: ast.FunctionDef) -> list[ast.stmt]:
    body = function.body
    first = body[0] if body else None
    documented = isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
    return body[1:] if documented else body


def _guards_zero(function: ast.FunctionDef, name: str) -> bool:
    """Zero is handled before the division, by a statement or a conditional expression."""
    covers_zero = {("eq", 0), ("lt", 1), ("lt", 0.5)}
    for statement in _statements(function):
        if isinstance(statement, ast.If):
            result = statement.body[0] if len(statement.body) == 1 else None
            returns_zero = isinstance(result, ast.Return) and _number(result.value) == 0
            if returns_zero and _threshold(statement.test, name) in covers_zero:
                return True
        if isinstance(statement, ast.Return):
            value = statement.value
            if not isinstance(value, ast.IfExp):
                return False
            if _number(value.body) == 0 and _threshold(value.test, name) in covers_zero:
                return True
            truthy = isinstance(value.test, ast.Name) and value.test.id == name
            positive = truthy or _threshold(value.test, name) == ("ge", 1)
            return _number(value.orelse) == 0 and positive
    return False


def _default(function: ast.FunctionDef, name: str) -> int | float | None:
    arguments = [*function.args.posonlyargs, *function.args.args]
    defaults = dict(
        zip((a.arg for a in reversed(arguments)), reversed(function.args.defaults), strict=False)
    )
    return _number(defaults.get(name))


def _returned_threshold(function: ast.FunctionDef, name: str) -> tuple[str, float] | None:
    statements = _statements(function)
    if len(statements) == 1 and isinstance(statements[0], ast.Return) and statements[0].value:
        return _threshold(statements[0].value, name)
    return None


def constants(source: str) -> dict[str, int | float]:
    tree = parse(source)
    found = {}
    for node in tree.body if tree else []:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            value = _number(node.value)
            if value is not None:
                found[node.targets[0].id] = value
    return found


def failure(check: dict[str, Any], source: str | None) -> str | None:
    """Why a test fails, in words a developer would see, or None when it passes."""
    if source is None:
        return "file is missing"
    tree = parse(source)
    if tree is None:
        return "SyntaxError"
    kind, name = check["kind"], check["parameter"]
    if kind == "constants":
        values = constants(source).values()
        return None if values and all(v > 0 for v in values) else "a constant is not positive"
    function = _function(tree, check["function"])
    if function is None:
        return f"NameError: {check['function']} is not defined"
    if kind == "guard":
        passed = _guards_zero(function, name)
        return None if passed else f"ZeroDivisionError when {name} is 0, expected 0"
    if kind == "default":
        actual, wanted = _default(function, name), check["expected"]
        return None if actual == wanted else f"default {name} is {actual}, expected {wanted}"
    if kind == "boundary":
        wanted = check["expected"]
        if _returned_threshold(function, name) == ("ge", wanted):
            return None
        return f"{check['function']}({wanted}) returned False, expected True"
    raise ValueError(f"unknown check {kind}")


def _definitions(tree: ast.Module) -> dict[str, str]:
    named = {}
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.FunctionDef):
            key = node.name
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
        else:
            key = f"statement {index}"
        named[key] = ast.dump(node)
    return named


def changes_only(original: str, new: Any, names: set[str]) -> bool:
    """True when nothing but the named top-level definitions differs."""
    before, after = parse(original), parse(new) if isinstance(new, str) else None
    if before is None or after is None:
        return False
    old, current = _definitions(before), _definitions(after)
    return old.keys() == current.keys() and all(
        old[key] == current[key] for key in old if key not in names
    )
