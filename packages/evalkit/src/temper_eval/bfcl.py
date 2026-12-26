"""BFCL v4 through the pinned scorer. Runs in the `bfcl` environment.

BFCL expects the server to parse tool calls. The handler here asks for raw text and uses Temper's
own parsers, so a call that is malformed in our suites is also malformed in BFCL.

    python -m temper_eval.bfcl <run ID> <family> <output directory>

It reads OPENAI_BASE_URL and OPENAI_API_KEY.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any

from .external import BFCL_CATEGORIES
from .metrics import IncompleteResultsError

PREFIX = "BFCL_v4"


def register(run_id: str, family: str) -> None:
    """Add the served model to BFCL's registry for this process."""
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
    from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler
    from temper_engine.parsers import parse_reply
    from temper_engine.wire import wire_name
    from temper_sandbox.core.errors import MalformedReplyError

    class RawTextHandler(OpenAICompletionsHandler):
        def _query_FC(self, inference_data: dict) -> Any:
            messages, tools = inference_data["message"], inference_data["tools"]
            inference_data["inference_input_log"] = {"message": repr(messages), "tools": tools}
            extra: dict[str, Any] = {"skip_special_tokens": False}
            if family == "gemma4":
                extra["chat_template_kwargs"] = {"enable_thinking": False}
            options = {"tools": tools, "tool_choice": "none"} if tools else {}
            response, latency = self.generate_with_backoff(
                messages=messages,
                model=self.model_name,
                temperature=self.temperature,
                extra_body=extra,
                **options,
            )
            response.temper_turn = len(messages)  # makes call IDs unique in a conversation
            return response, latency

        def _parse_query_response_FC(self, api_response: Any) -> dict:
            text = api_response.choices[0].message.content or ""
            history: dict[str, Any] = {"role": "assistant", "content": text}
            answer: Any = text
            identifiers: list[str] = []
            try:
                reply = parse_reply(family, text)
            except MalformedReplyError:
                reply = None
            if reply is not None and reply.tool_calls:
                identifiers = [
                    f"c{api_response.temper_turn:04d}{index:04d}"
                    for index in range(len(reply.tool_calls))
                ]
                functions = [
                    {"name": wire_name(call.name), "arguments": json.dumps(call.arguments)}
                    for call in reply.tool_calls
                ]
                answer = [{function["name"]: function["arguments"]} for function in functions]
                history["content"] = reply.content or ""
                history["tool_calls"] = [
                    {"id": identifier, "type": "function", "function": function}
                    for identifier, function in zip(identifiers, functions, strict=True)
                ]
            return {
                "model_responses": answer,
                "model_responses_message_for_chat_history": history,
                "tool_call_ids": identifiers,
                "input_token": api_response.usage.prompt_tokens,
                "output_token": api_response.usage.completion_tokens,
            }

    MODEL_CONFIG_MAPPING[run_id] = ModelConfig(
        model_name=run_id,
        display_name=run_id,
        url="",
        org="temper",
        license="",
        model_handler=RawTextHandler,
        is_fc_model=True,
        underscore_to_dot=True,
    )


def read(output: Path) -> dict[str, Any]:
    """Per-category accuracy. Every pinned category must be complete."""
    categories = {}
    for category, expected in BFCL_CATEGORIES.items():
        found = sorted(output.rglob(f"{PREFIX}_{category}_score.json"))
        if len(found) != 1:
            raise IncompleteResultsError(f"BFCL {category} has {len(found)} score files, need one")
        summary = json.loads(found[0].read_text("utf-8").split("\n", 1)[0])
        if summary["total_count"] != expected:
            raise IncompleteResultsError(
                f"BFCL {category} scored {summary['total_count']} of {expected} entries"
            )
        categories[category] = {
            "accuracy": summary["correct_count"] / summary["total_count"],
            "correct": summary["correct_count"],
            "total": summary["total_count"],
        }
    correct = sum(row["correct"] for row in categories.values())
    total = sum(row["total"] for row in categories.values())
    return {"value": correct / total, "n": total, "categories": categories}


def main() -> int:
    run_id, family, directory = sys.argv[1:]
    output = Path(directory).resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ["BFCL_PROJECT_ROOT"] = str(output)  # BFCL reads this when it is imported
    register(run_id, family)
    from bfcl_eval.__main__ import cli

    chosen = ["--model", run_id, "--test-category", ",".join(BFCL_CATEGORIES)]
    cli(["generate", *chosen, "--num-threads", "32"], standalone_mode=False)
    cli(["evaluate", *chosen], standalone_mode=False)
    print(json.dumps(read(output)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
