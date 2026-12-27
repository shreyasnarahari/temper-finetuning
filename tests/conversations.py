"""Short conversations that cover every shape a training row can have."""

from temper_sandbox.core.records import Message, ToolCall


class Tool:
    name = "ops.get_flag"
    description = "Read one flag."
    parameters = {  # noqa: RUF012
        "type": "object",
        "properties": {"key": {"type": "string"}},
        "required": ["key"],
    }


def call(step, index, key):
    return ToolCall(id=f"call_{step}_{index}", name="ops.get_flag", arguments={"key": key})


def result(step, index, content):
    return Message(
        role="tool", content=content, tool_call_id=f"call_{step}_{index}", name="ops.get_flag"
    )


SYSTEM = Message(role="system", content="You run operations.")
USER = Message(role="user", content="Is flag a on?")
CASES = {
    "final answer": [SYSTEM, USER, Message(role="assistant", content="It is on.")],
    "no system prompt": [USER, Message(role="assistant", content="Which flag?")],
    "call, result and answer": [
        SYSTEM,
        USER,
        Message(role="assistant", tool_calls=[call(1, 0, "a")]),
        result(1, 0, '{"on":true}'),
        Message(role="assistant", content="It is on."),
    ],
    "parallel calls": [
        SYSTEM,
        USER,
        Message(role="assistant", tool_calls=[call(1, 0, "a"), call(1, 1, "b")]),
        result(1, 0, '{"on":true}'),
        result(1, 1, '{"on":false}'),
        Message(role="assistant", content="Only a is on."),
    ],
    "two user turns": [
        SYSTEM,
        USER,
        Message(role="assistant", tool_calls=[call(1, 0, "a")]),
        result(1, 0, '{"on":true}'),
        Message(role="assistant", content="It is on."),
        Message(role="user", content="And b?"),
        Message(role="assistant", tool_calls=[call(2, 0, "b")]),
        result(2, 0, '{"error":"not found"}'),
        Message(role="assistant", content="There is no flag b."),
    ],
    "unicode": [SYSTEM, USER, Message(role="assistant", content="Zürich 東京 🚲 – fertig.")],
}
