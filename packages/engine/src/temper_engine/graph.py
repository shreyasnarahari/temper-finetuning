"""The generation loop as a LangGraph state machine.

propose -> rollout (one per sample) -> verify -> critique -> dedupe -> quota gate -> audit ->
persist, then back to propose until the quotas are full or a stop rule applies.
"""

import operator
from collections import Counter
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send

from .engine import Engine, State
from .nodes.audit import audit, due
from .nodes.critique import critique
from .nodes.dedupe import dedupe
from .nodes.persist import persist
from .nodes.propose import propose_tasks
from .nodes.quota_gate import quota_gate
from .nodes.rollout import rollout
from .nodes.verify import verify


def merge_counts(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:
    return dict(Counter(left) + Counter(right))


class EngineState(TypedDict, total=False):
    """Plain JSON values. Trajectories stay in the ledger and are referred to by name.

    `rollouts`, `kept` and `stats` belong to one batch and are emptied by the next proposal. Totals
    are always read from the ledger.
    """

    batch_id: str
    sequence: int
    tasks: list[dict[str, Any]]
    rollouts: Annotated[list[str], operator.add]
    kept: Annotated[list[str], operator.add]
    stats: Annotated[dict[str, int], merge_counts]
    decisions: dict[str, dict[str, Any]]
    selection: dict[str, Any]
    audits: list[dict[str, Any]]
    stop: str | None


class RolloutInput(TypedDict):
    task: dict[str, Any]
    sample_index: int
    temperature: float


async def fan_out(engine: Engine, state: State) -> list[Send] | str:
    if state["stop"]:
        return END
    temperatures = engine.config.sample_temperatures
    return [
        Send(
            "rollout",
            RolloutInput(task=work["task"], sample_index=index, temperature=temperatures[index]),
        )
        for work in state["tasks"]
        for index in work["samples"]
    ]


async def after_audit(engine: Engine, state: State) -> str:
    return "audit" if due(engine, state) else "persist"


async def after_persist(engine: Engine, state: State) -> str:
    return END if state["stop"] else "propose_tasks"


def build_graph(engine: Engine, checkpointer: BaseCheckpointSaver | None) -> CompiledStateGraph:
    """Nodes and routers are all async. LangGraph would run a plain function in a worker thread,
    and the ledger belongs to the thread that opened it."""

    def bound(step: Callable[[Engine, State], Awaitable[Any]]) -> Any:
        async def run(state: State) -> Any:
            return await step(engine, state)

        return run

    graph = StateGraph(EngineState)
    for node in (propose_tasks, rollout, verify, critique, dedupe, quota_gate, audit, persist):
        graph.add_node(node.__name__, bound(node))
    graph.add_edge(START, "propose_tasks")
    graph.add_conditional_edges("propose_tasks", bound(fan_out), ["rollout", END])
    graph.add_edge("rollout", "verify")
    graph.add_edge("verify", "critique")
    graph.add_edge("critique", "dedupe")
    graph.add_edge("dedupe", "quota_gate")
    graph.add_edge("quota_gate", "audit")
    graph.add_conditional_edges("audit", bound(after_audit), ["audit", "persist"])
    graph.add_conditional_edges("persist", bound(after_persist), ["propose_tasks", END])
    return graph.compile(checkpointer=checkpointer)
