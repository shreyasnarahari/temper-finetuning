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


def test_minhash_recognizes_a_duplicate():
    first, second = MinHash(num_perm=64), MinHash(num_perm=64)
    for sketch in (first, second):
        sketch.update(b"rollback the deploy")
    assert first.jaccard(second) == 1.0
