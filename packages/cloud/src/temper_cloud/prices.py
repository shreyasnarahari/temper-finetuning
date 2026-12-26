"""Dated price table. Refresh AS_OF and the rates from the provider pages before booking.

Read on 2026-12-26 from https://www.runpod.io/pricing and https://modal.com/pricing.
"""

from dataclasses import dataclass
from datetime import date, timedelta

from .spec import CpuAllocation

AS_OF = date(2026, 12, 26)
MAX_AGE = timedelta(days=30)

# Micro-dollars per GPU hour.
RUNPOD_GPU = {
    "NVIDIA L40S": 1_090_000,
    "NVIDIA RTX 6000 Ada Generation": 1_090_000,
    "NVIDIA L40": 820_000,
    "NVIDIA RTX A6000": 690_000,
    "NVIDIA A40": 590_000,
}
MODAL_GPU = {"L40S": 553 * 3600}  # $0.000553 per second

# Modal bills CPU and memory on top of the GPU. The source plan's $1.99 leaves these out.
MODAL_CPU_CORE = 47_160  # $0.0000131 per physical core per second
MODAL_MEMORY_GIB = 7_992  # $0.00000222 per GiB per second

RUNPOD_NETWORK_STORAGE_GB_MONTH = 90_000  # $0.09, from the source plan


class UnknownRateError(RuntimeError):
    """No current price exists for the requested hardware, so the launch must not happen."""


@dataclass(frozen=True)
class Rate:
    """Hourly price by component, in micro-dollars."""

    provider: str
    hardware: str
    gpu: int = 0
    cpu: int = 0
    memory: int = 0
    as_of: date = AS_OF

    @property
    def total(self) -> int:
        return self.gpu + self.cpu + self.memory


def require_fresh(today: date, as_of: date = AS_OF) -> None:
    if today - as_of > MAX_AGE:
        raise UnknownRateError(
            f"prices were read on {as_of}; refresh temper_cloud/prices.py before booking"
        )


def runpod_rate(candidates: list[str]) -> Rate:
    """Price a pod at its most expensive candidate, since any of them may be allocated."""
    unknown = [gpu for gpu in candidates if gpu not in RUNPOD_GPU]
    if unknown or not candidates:
        raise UnknownRateError(f"no RunPod price for {unknown or 'an empty candidate list'}")
    dearest = max(candidates, key=lambda gpu: RUNPOD_GPU[gpu])
    return Rate("runpod", dearest, gpu=RUNPOD_GPU[dearest])


def modal_rate(gpu: str | None, cores: int, memory_gib: int) -> Rate:
    if gpu is not None and gpu not in MODAL_GPU:
        raise UnknownRateError(f"no Modal price for {gpu}")
    return Rate(
        "modal",
        gpu or f"cpu-{cores}c-{memory_gib}g",
        gpu=MODAL_GPU[gpu] if gpu else 0,
        cpu=cores * MODAL_CPU_CORE,
        memory=memory_gib * MODAL_MEMORY_GIB,
    )


def runpod_cpu_rate(allocation: CpuAllocation) -> Rate:
    raise UnknownRateError(
        f"no RunPod CPU price for {allocation.vcpus} vCPU and {allocation.ram_gb} GB; "
        "read /v2/catalog/cpus and add it before launching"
    )


LOCAL = Rate("local", "local")
