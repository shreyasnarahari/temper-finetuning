"""LangGraph 1.3.3 and the SQLite checkpointer 3.2.0 work together before M2 depends on them."""

import operator
import sqlite3
from typing import Annotated, TypedDict

import pytest

pytest.importorskip("langgraph", reason="needs the engine group")

from datasketch import MinHash
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt


class State(TypedDict):
    tasks: list[int]
    done: Annotated[list[int], operator.add]


def build(path):
    graph = StateGraph(State)
    graph.add_node("rollout", lambda payload: {"done": [payload["task"] * 10]})
    graph.add_node("audit", lambda state: {"done": [interrupt(sorted(state["done"]))]})
    fan_out = lambda state: [Send("rollout", {"task": task}) for task in state["tasks"]]  # noqa: E731
    graph.add_conditional_edges(START, fan_out, ["rollout"])
    graph.add_edge("rollout", "audit")
    graph.add_edge("audit", END)
    return graph.compile(checkpointer=SqliteSaver(sqlite3.connect(path, check_same_thread=False)))


def test_fan_out_interrupt_and_resume_from_disk(tmp_path):
    thread = {"configurable": {"thread_id": "batch-1"}}
    paused = build(tmp_path / "graph.sqlite").invoke({"tasks": [1, 2, 3], "done": []}, thread)
    assert paused["__interrupt__"][0].value == [10, 20, 30]
    # A new graph on the same file continues without running the rollouts again.
    resumed = build(tmp_path / "graph.sqlite").invoke(Command(resume=99), thread)
    assert sorted(resumed["done"]) == [10, 20, 30, 99]


def test_a_reraised_error_loses_its_rollout_on_resume(tmp_path):
    """Why the engine does not use LangGraph's node error handler.

    If this test fails after an upgrade, the handler may have become safe to use.
    """
    import asyncio

    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    from langgraph.errors import NodeError

    broken = [True]

    async def rollout(payload):
        if payload["task"] == 1 and broken[0]:
            raise KeyError("a bug")
        return {"done": [payload["task"]]}

    async def handler(state, error: NodeError):
        raise error.error

    async def finish(state):
        return {}

    async def go(name, **options):
        graph = StateGraph(State)
        graph.add_node("rollout", rollout, **options)
        graph.add_node("finish", finish)
        fan_out = lambda state: [Send("rollout", {"task": task}) for task in state["tasks"]]  # noqa: E731
        graph.add_conditional_edges(START, fan_out, ["rollout"])
        graph.add_edge("rollout", "finish")
        graph.add_edge("finish", END)
        broken[0] = True
        async with AsyncSqliteSaver.from_conn_string(str(tmp_path / name)) as saver:
            compiled = graph.compile(checkpointer=saver)
            thread = {"configurable": {"thread_id": "t"}}
            with pytest.raises(KeyError):
                await compiled.ainvoke({"tasks": [0, 1, 2], "done": []}, thread)
            broken[0] = False
            return sorted((await compiled.ainvoke(None, thread))["done"])

    assert asyncio.run(go("plain")) == [0, 1, 2]
    assert asyncio.run(go("handler", error_handler=handler)) == [0, 2]


def test_minhash_recognizes_a_duplicate():
    first, second = MinHash(num_perm=64), MinHash(num_perm=64)
    for sketch in (first, second):
        sketch.update(b"rollback the deploy")
    assert first.jaccard(second) == 1.0
