"""Give the open slots to rows that keep every quota reachable."""

from ..engine import Engine, State
from ..quotas import Row, select


async def quota_gate(engine: Engine, state: State) -> State:
    """Waiting rows are asked first, because a rejection may have freed a slot for them."""
    if engine.ledger.committed(state["batch_id"]):
        return {}
    decisions = state["decisions"]
    by_id = {d["traj_id"]: d for d in decisions.values() if d["traj_id"]}
    templates = {
        f"{w['task']['task_id']}#{index}": f"{w['task']['domain']}/{w['task']['template']}"
        for w in state["tasks"]
        for index in w["samples"]
    }
    names = {d["traj_id"]: name for name, d in decisions.items() if d["traj_id"]}
    fresh = [
        Row(traj_id, templates[names[traj_id]], tuple(by_id[traj_id]["behaviors"]))
        for traj_id in state["kept"]
    ]
    population = engine.population()
    chosen = select(population, [*engine.ledger.reserve(), *fresh])
    return {
        "selection": {
            "accepted": [row.traj_id for row in chosen.accepted],
            "displaced": [row.traj_id for row in chosen.displaced],
            "deferred": chosen.deferred,
            "deficits": population.deficits(),
        }
    }
