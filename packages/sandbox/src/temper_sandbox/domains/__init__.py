"""The six domains. pr_review is held out and never enters training data."""

from functools import cache
from importlib import import_module

from ..core.domain import SandboxDomain
from ..core.splits import HELDOUT_DOMAIN

TRAINING_DOMAINS = ("ops", "triage", "research", "incident", "coding")
DOMAINS = (*TRAINING_DOMAINS, HELDOUT_DOMAIN)


@cache
def load_domain(name: str) -> SandboxDomain:
    if name not in DOMAINS:
        raise KeyError(f"unknown domain {name}")
    return import_module(f"{__name__}.{name}.tasks").DOMAIN
