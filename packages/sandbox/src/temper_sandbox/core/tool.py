"""Tools with typed arguments and structured errors."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, get_type_hints

from pydantic import BaseModel, ConfigDict, ValidationError

from .errors import ToolError
from .hashing import canonical_json
from .records import ToolSpec
from .state import World


class ToolArgs(BaseModel):
    """Strict arguments. "17" is not 17, and an unknown field is an error."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class NoArgs(ToolArgs):
    pass


def _without_titles(schema: Any) -> Any:
    """Drop the titles that Pydantic adds, unless "title" is itself an argument name."""
    if isinstance(schema, list):
        return [_without_titles(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    cleaned = {}
    for key, value in schema.items():
        if key == "title" and isinstance(value, str):
            continue
        if key == "properties":
            cleaned[key] = {name: _without_titles(item) for name, item in value.items()}
        else:
            cleaned[key] = _without_titles(value)
    return cleaned


def argument_error(error: ValidationError) -> ToolError:
    """The first problem in a stable order, without echoing the rejected value."""
    problems = sorted(
        error.errors(include_url=False, include_input=False),
        key=lambda item: ([str(part) for part in item["loc"]], item["type"]),
    )
    first = problems[0]
    field = ".".join(str(part) for part in first["loc"])
    kind = first["type"]
    if kind == "extra_forbidden":
        return ToolError("unknown_field", field=field)
    if kind == "missing":
        return ToolError("missing_argument", field=field)
    if kind.endswith("_type") or kind.endswith("_parsing") or kind == "is_instance_of":
        return ToolError("invalid_type", field=field, expected=first["msg"])
    return ToolError("invalid_value", field=field, expected=first["msg"])


@dataclass(frozen=True)
class Tool:
    spec: ToolSpec
    args: type[ToolArgs]
    run: Callable[[World, Any], Any]

    def parse(self, arguments: Mapping[str, Any]) -> ToolArgs:
        try:
            canonical_json(arguments).encode("utf-8")
        except (ValueError, TypeError, RecursionError):  # NaN, lone surrogates, absurd nesting
            raise ToolError("invalid_value", field="", expected="plain JSON values") from None
        try:
            return self.args.model_validate(dict(arguments))
        except ValidationError as error:
            raise argument_error(error) from None


class ToolRegistry:
    """The tools of one domain. Registering a name twice fails at import time."""

    def __init__(self, domain: str) -> None:
        self.domain = domain
        self._tools: dict[str, Tool] = {}

    def tool(self, *, mutates: bool = False) -> Callable[[Callable], Callable]:
        """Register a function. Its docstring is the description, its annotation the schema."""

        def register(function: Callable[[World, Any], Any]) -> Callable[[World, Any], Any]:
            name = f"{self.domain}.{function.__name__}"
            if name in self._tools:
                raise ValueError(f"tool {name} is registered twice")
            args = get_type_hints(function)["args"]
            spec = ToolSpec(
                name=name,
                description=" ".join((function.__doc__ or "").split()),
                parameters=_without_titles(args.model_json_schema()),
                domain=self.domain,
                mutates=mutates,
            )
            self._tools[name] = Tool(spec, args, function)
            return function

        return register

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs(self) -> list[ToolSpec]:
        return [self._tools[name].spec for name in sorted(self._tools)]
