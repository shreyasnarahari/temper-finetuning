"""Compare our training tokens with the libraries inside the two images.

    # 1. In the CPU environment, with the tokenizers in ~/.cache/temper/tokenizers/<family>:
    PYTHONPATH=tests python infra/docker/check_rendering.py export /tmp/check
    # 2. In the serving image, with /tmp/check and the tokenizers mounted:
    python check_rendering.py serving /check /tokenizers
    # 3. In the training image, on a GPU because Unsloth needs one:
    python check_rendering.py unsloth /check /tokenizers

`serving` rebuilds the prompt of every reply with the tokenizer that vLLM uses. `unsloth` compares
the labels with Unsloth's own response mask, which finds replies by their role markers.
"""

import copy
import json
import sys
from pathlib import Path
from typing import Any

FAMILIES = ("gemma-4-31b", "gemma-4-e4b", "ministral-3-14b")
MARKERS = {
    "gemma-4-31b": ("<|turn>user\n", "<|turn>model\n"),
    "gemma-4-e4b": ("<|turn>user\n", "<|turn>model\n"),
    "ministral-3-14b": ("[INST]", "[/INST]"),
}


def export(target: Path, per_shard: int = 60) -> dict[str, Any]:
    from temper_engine.dataset import FileEntry, read_manifest, read_shard
    from temper_engine.wire import wire_messages, wire_tools
    from temper_sandbox.domains import TRAINING_DOMAINS, load_domain
    from temper_train.data.masking import build
    from temper_train.data.render import RenderError, normalize
    from temper_train.data.rows import conversation
    from trainkit import _episode, real_family

    root = Path("data/imports-v2")
    records = [
        record
        for entry in map(FileEntry.model_validate, read_manifest(root)["files"])
        if entry.kind == "imports"
        for record in read_shard(root, entry)[:per_shard]
    ]
    records += [_episode(d, t, 11) for d in TRAINING_DOMAINS for t in load_domain(d).templates]
    target.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name in FAMILIES:
        family, rows = real_family(name), []
        assert family is not None
        for record in records:
            messages, tools = conversation(record)
            try:
                example = build(family, messages, tools)
            except RenderError:
                continue
            if len(example.input_ids) <= 6000:
                rows.append(
                    {
                        "messages": wire_messages(normalize(family, messages)),
                        "tools": wire_tools(list(tools)),
                        "ids": example.input_ids,
                        "spans": example.spans,
                        "primer": family.spec.primer,
                    }
                )
        (target / f"{name}.json").write_text(json.dumps(rows), "utf-8")
        counts[name] = len(rows)
    return counts


def _server_prompt(name: str, tokenizers: Path) -> tuple[Any, Any]:
    path = str(tokenizers / name)
    if name.startswith("ministral"):
        from vllm.tokenizers.mistral import MistralTokenizer

        mistral = MistralTokenizer.from_pretrained(path)

        def prompt(messages: Any, tools: Any) -> list[int]:
            return mistral.apply_chat_template(messages, tools=tools, add_generation_prompt=True)

        return mistral, prompt
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path)

    def prompt(messages: Any, tools: Any) -> list[int]:
        for message in messages:  # vLLM decodes the arguments before it applies the template
            for call in message.get("tool_calls", ()):
                call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        return tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )

    return tokenizer, prompt


def _without(ids: list[int], primer: list[int]) -> list[int]:
    """Drop the empty thought of earlier turns. The server only keeps the newest one."""
    kept, position, size = [], 0, len(primer)
    while position < len(ids):
        here = ids[position : position + size] == primer
        if primer and here and position + size != len(ids):
            position += size
        else:
            kept.append(ids[position])
            position += 1
    return kept


def serving(source: Path, tokenizers: Path) -> dict[str, Any]:
    report = {}
    for name in FAMILIES:
        tokenizer, prompt = _server_prompt(name, tokenizers)
        rows = json.loads((source / f"{name}.json").read_text("utf-8"))
        primer = rows[0]["primer"]
        marker = tokenizer.encode(primer, add_special_tokens=False) if primer else []
        found = {"rows": len(rows), "prompts": 0, "identical": 0, "identical_but_for_primers": 0}
        for row in rows:
            turns = [i for i, m in enumerate(row["messages"]) if m["role"] == "assistant"]
            for turn, (start, _) in zip(turns, row["spans"], strict=True):
                messages, tools = copy.deepcopy((row["messages"][:turn], row["tools"]))
                theirs, ours = list(prompt(messages, tools or None)), row["ids"][:start]
                found["prompts"] += 1
                found["identical"] += theirs == ours
                found["identical_but_for_primers"] += theirs == _without(ours, marker)
        report[name] = found
    return report


def unsloth(source: Path, tokenizers: Path) -> dict[str, Any]:
    import unsloth  # noqa: F401  # patches transformers, so it comes first

    from transformers import AutoTokenizer  # isort: skip
    from unsloth_zoo.dataset_utils import train_on_responses_only  # isort: skip

    report = {}
    for name, (user, model) in MARKERS.items():
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizers / name))
        label = train_on_responses_only(
            None,
            instruction_part=user,
            response_part=model,
            tokenizer=tokenizer,
            return_function=True,
        )
        rows = json.loads((source / f"{name}.json").read_text("utf-8"))
        extra: dict[str, int] = {}
        missing = 0
        for row, theirs in zip(
            rows, label({"input_ids": [r["ids"] for r in rows]})["labels"], strict=True
        ):
            ours = [False] * len(row["ids"])
            for start, end in row["spans"]:
                ours[start:end] = [True] * (end - start)
            run: list[int] = []
            columns = ([*row["ids"], 0], [*theirs, -100], [*ours, False])
            for token, value, mine in zip(*columns, strict=True):
                scored = int(value) != -100
                missing += mine and not scored
                if scored and not mine:
                    run.append(token)
                elif run:
                    text = tokenizer.decode(run)
                    extra[text] = extra.get(text, 0) + 1
                    run = []
        report[name] = {"rows": len(rows), "only_ours": missing, "only_unsloth": extra}
    return report


if __name__ == "__main__":
    mode, *paths = sys.argv[1:]
    work = {"export": export, "serving": serving, "unsloth": unsloth}[mode]
    print("RESULT " + json.dumps(work(*map(Path, paths))))
