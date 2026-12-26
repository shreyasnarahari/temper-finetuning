"""Play one task once and store the answer before anything judges it."""

import asyncio

from temper_sandbox.core.episode import run_attempt
from temper_sandbox.core.records import Task
from temper_sandbox.core.rng import derive_seed
from temper_sandbox.domains import load_domain

from ..config import ENGINE_VERSION
from ..engine import Engine, State, attempt_name

ENGINE_NAME = f"temper-engine/{ENGINE_VERSION}"


def sampling_seed(campaign_seed: int, task_id: str, sample_index: int) -> int:
    return derive_seed(campaign_seed, "sample", task_id, str(sample_index)) % 2**31


async def rollout(engine: Engine, payload: State) -> State:
    """The payload is a task, a sample index and a temperature.

    LangGraph offers a node timeout and an error handler. Neither is used: after a handler re-raises
    a programming error, a resumed run skips that rollout without a word. The deadline is applied
    here, and any other exception stops the batch and is raised again until it is fixed.
    """
    task = Task.model_validate(payload["task"])
    index, temperature = payload["sample_index"], payload["temperature"]
    ledger, config = engine.ledger, engine.config
    key = engine.key(task.task_id, index)
    done = {"rollouts": [attempt_name(key)]}
    if ledger.attempt(key) is not None or ledger.failed_in_open_batch(key):
        return done
    seed = sampling_seed(config.seed, task.task_id, index)
    policy = engine.sampler.policy(
        task, index, temperature, seed, lambda log: ledger.log_request(key, log)
    )
    ledger.launch(key)
    engine.hook("launched")
    try:
        async with asyncio.timeout(config.rollout_deadline_seconds) as deadline:
            envelope = await run_attempt(
                task,
                load_domain(task.domain),
                policy,
                model_id=key.model_id,
                sample_index=index,
                source="teacher",
                license=config.license,
                engine_version=ENGINE_NAME,
                namespace=config.namespace,
            )
    except TimeoutError:
        if not deadline.expired():
            raise
        seconds = config.rollout_deadline_seconds
        ledger.record_failure(key, "timeout", f"no answer within {seconds:g} s, retries included")
        return done
    engine.hook("reply_received")
    if envelope.status == "incomplete":
        detail = envelope.failure or ""
        overflow = detail.startswith("ContextOverflowError")
        ledger.record_failure(key, "context_overflow" if overflow else "transport", detail)
    else:
        ledger.record_attempt(key, envelope, temperature, seed)
        engine.hook("attempt_stored")
    return done
