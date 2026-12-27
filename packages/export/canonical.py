"""Prompts that every runtime must build exactly as training did.

    python packages/export/canonical.py          # writes configs/export/prompts/<model>.json

Each case ends right before the model speaks. The files hold the expected text and token IDs, so a
server can be checked from any machine: `temper-eval check-server`.
"""

import json
from pathlib import Path
from typing import Any

import typer
from settings import load_all
from temper_sandbox.core.records import Message, ToolCall
from temper_train.data.families import TextFamily, load_specs, open_family
from temper_train.data.render import inference_prompt, normalize

TARGET = Path("configs/export/prompts")
SYSTEM = Message(role="system", content="You run operations. Use the tools. Ask if unsure.")


class Tool:
    def __init__(self, name: str, description: str, **properties: Any) -> None:
        self.name, self.description = name, description
        self.parameters = {
            "type": "object",
            "properties": properties,
            "required": sorted(properties)[:1],
        }


FLAG = Tool("ops.get_flag", 'Read one flag, for example "beta".', key={"type": "string"})
ROUTE = Tool(
    "ops.set_route",
    "Send traffic to a target.",
    service={"type": "string", "enum": ["web", "api"]},
    rules={
        "type": "array",
        "items": {"type": "object", "properties": {"share": {"type": "number"}}},
    },
    dry_run={"type": "boolean"},
)


def user(text: str) -> Message:
    return Message(role="user", content=text)


def say(text: str) -> Message:
    return Message(role="assistant", content=text)


def calls(step: int, *items: tuple[str, dict[str, Any]]) -> Message:
    made = [
        ToolCall(id=f"call_{step}_{i}", name=name, arguments=arguments)
        for i, (name, arguments) in enumerate(items)
    ]
    return Message(role="assistant", tool_calls=made)


def result(step: int, index: int, name: str, content: Any) -> Message:
    text = json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return Message(role="tool", content=text, tool_call_id=f"call_{step}_{index}", name=name)


def _long() -> list[Message]:
    found = [SYSTEM]
    for step in range(1, 13):
        key = f"region-{step}/checkout"
        found += [
            user(f"Step {step}: is {key} on? " + "Compare it with the last answer. " * 6),
            calls(step, ("ops.get_flag", {"key": key})),
            result(step, 0, "ops.get_flag", {"key": key, "on": step % 2 == 0, "owner": "team-a"}),
            say(f"{key} is {'on' if step % 2 == 0 else 'off'}."),
        ]
    return [*found, user("Which ones were off?")]


# Text that looks like a control token is left out on purpose. Mistral's tokenizer keeps it as text,
# training and llama.cpp turn it into the token. The sandbox and the imports contain none.
NESTED = {
    "service": "web",
    "rules": [
        {"share": 0.25, "match": {"path": 'a "quoted" \\\\ path\\n', "tags": ["x", "{y}: z,"]}},
        {"share": 1, "match": None},
    ],
    "dry_run": True,
}
# Name, messages, tools
CASES: list[tuple[str, list[Message], list[Tool]]] = [
    ("direct", [SYSTEM, user("What is a feature flag?")], [FLAG, ROUTE]),
    ("no-system-prompt", [user("What is a feature flag?")], [FLAG]),
    ("no-tools", [SYSTEM, user("Say hello.")], []),
    ("clarify", [SYSTEM, user("Turn it on."), say("Which flag do you mean?"), user("b")], [FLAG]),
    (
        "single",
        [
            *(SYSTEM, user("Is a on?"), calls(1, ("ops.get_flag", {"key": "a"}))),
            result(1, 0, "ops.get_flag", {"on": True}),
        ],
        [FLAG],
    ),
    (
        "parallel",
        [
            *(SYSTEM, user("Are a and b on?")),
            calls(1, ("ops.get_flag", {"key": "a"}), ("ops.get_flag", {"key": "b"})),
            result(1, 0, "ops.get_flag", {"on": True}),
            result(1, 1, "ops.get_flag", {"on": False}),
        ],
        [FLAG, ROUTE],
    ),
    (
        "nested",
        [
            *(SYSTEM, user("Route a quarter."), calls(1, ("ops.set_route", NESTED))),
            result(1, 0, "ops.set_route", {"ok": True, "applied": NESTED["rules"]}),
        ],
        [ROUTE],
    ),
    (
        "recovery",
        [
            *(SYSTEM, user("Is c on?"), calls(1, ("ops.get_flag", {"key": "C"}))),
            result(1, 0, "ops.get_flag", {"error": "not_found", "hint": "keys are lower case"}),
            calls(2, ("ops.get_flag", {"key": "c"})),
            result(2, 0, "ops.get_flag", {"on": True}),
        ],
        [FLAG],
    ),
    (
        "unicode",
        [
            *(SYSTEM, user("Ist „Zürich 東京 🚲“ an?\t\n\n  Danke…")),
            calls(1, ("ops.get_flag", {"key": "Zürich 東京 🚲"})),
            result(1, 0, "ops.get_flag", {"key": "Zürich 東京 🚲", "on": False}),
        ],
        [FLAG],
    ),
    ("long", _long(), [FLAG, ROUTE]),
]


def document(family: TextFamily) -> dict[str, Any]:
    rows = []
    for name, messages, tools in CASES:
        text = inference_prompt(family, messages, tools)
        rows.append(
            {
                "id": name,
                "messages": [
                    message.model_dump(mode="json", exclude_defaults=True) | {"role": message.role}
                    for message in normalize(family, messages)
                ],
                "tools": [
                    {"name": t.name, "description": t.description, "parameters": t.parameters}
                    for t in tools
                ],
                "text": text,
                "ids": family.tokenizer.encode(text, add_special_tokens=False).ids,
            }
        )
    markers = {
        "gemma4": ("<|tool_call>", "<tool_call|>", '<|"|>'),
        "ministral3": ("[TOOL_CALLS]", "[ARGS]"),
    }
    assert family.spec.parser is not None
    return {
        "model": family.spec.name,
        "parser": family.spec.parser,
        "tokenizer": family.digests,
        # The server must stop at these and must print those.
        "stops": {token: family.token_id(token) for token in family.spec.terminators},
        "markers": {token: family.token_id(token) for token in markers[family.spec.parser]},
        "cases": rows,
    }


def dump(found: dict[str, Any]) -> str:
    """Token IDs on one line each, so that a change stays readable."""
    ids = {row["id"]: row["ids"] for row in found["cases"]}
    shell = {**found, "cases": [{**row, "ids": f"@{row['id']}@"} for row in found["cases"]]}
    text = json.dumps(shell, indent=1, ensure_ascii=False)
    for name, row in ids.items():
        text = text.replace(f'"@{name}@"', json.dumps(row, separators=(",", ":")))
    return text + "\n"


def main(
    tokenizers: Path | None = typer.Option(None, help="<dir>/<model>. Default: the Hub cache."),
) -> None:
    """Render the canonical prompts with the pinned tokenizers and templates."""
    TARGET.mkdir(parents=True, exist_ok=True)
    for config in load_all(Path("configs/export")):
        spec = load_specs(config.families)[config.model]
        family = open_family(spec, tokenizers / config.model if tokenizers else None)
        (TARGET / f"{config.model}.json").write_text(dump(document(family)), "utf-8")
        typer.echo(f"wrote {TARGET / config.model}.json")


if __name__ == "__main__":
    typer.run(main)
