"""A 50-update LoRA job small enough for a CPU and strict enough to expose a bad resume.

Every random draw is an integer scaled by a power of two, so the fixture is identical on every
CPU and GPU. Each update also adds noise from torch's global generator. A restore that forgets the
generator, the sampler offset, the optimizer or the scheduler therefore changes the next loss.
"""

import json
import random
import signal
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict, PositiveInt
from safetensors.torch import load_file, save_file
from temper_sandbox.core.rng import make_rng
from torch import nn

from .checkpoint import CheckpointWriter, Position, Restored, restore_latest
from .exits import DONE, INTERRUPTED, PLANNED_STOP
from .hub_ckpt import should_save
from .identity import digest
from .store import CheckpointStore

SCALE = 32768


class SmokeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    steps: PositiveInt = 50
    rows: PositiveInt = 64
    features: PositiveInt = 16
    outputs: PositiveInt = 4
    rank: PositiveInt = 2
    alpha: PositiveInt = 4
    micro_batch: PositiveInt = 3
    accumulation: PositiveInt = 2
    learning_rate: float = 0.02
    weight_decay: float = 0.01
    warmup_steps: PositiveInt = 3
    noise: float = 0.05
    seed: int = 3407
    save_every: PositiveInt = 200
    milestones: tuple[int, ...] = (30,)

    @property
    def rows_per_update(self) -> int:
        return self.micro_batch * self.accumulation


def _grid(rng: random.Random, *shape: int) -> list:
    if len(shape) == 1:
        return [rng.randrange(-SCALE, SCALE) for _ in range(shape[0])]
    return [_grid(rng, *shape[1:]) for _ in range(shape[0])]


class Fixture:
    """Inputs, base weights, adapter start and the hidden low-rank target, all as integers."""

    def __init__(self, config: SmokeConfig) -> None:
        def draw(label: str, *shape: int) -> list:
            return _grid(make_rng(config.seed, "smoke", label), *shape)

        self.raw = {
            "inputs": draw("inputs", config.rows, config.features),
            "base": draw("base", config.outputs, config.features),
            "lora_a": draw("lora_a", config.rank, config.features),
            "target_a": draw("target_a", config.rank, config.features),
            "target_b": draw("target_b", config.outputs, config.rank),
        }
        self.row_ids = [f"row-{index:05d}" for index in range(config.rows)]
        self.digest = digest({"raw": self.raw, "row_ids": self.row_ids})

    def tensor(self, name: str, device: torch.device) -> torch.Tensor:
        return torch.tensor(self.raw[name], dtype=torch.float32, device=device) / SCALE


class LoRALinear(nn.Module):
    def __init__(self, base: torch.Tensor, lora_a: torch.Tensor, alpha: int) -> None:
        super().__init__()
        rank = lora_a.shape[0]
        self.register_buffer("base", base, persistent=False)
        self.lora_a = nn.Parameter(lora_a.clone())
        self.lora_b = nn.Parameter(torch.zeros(base.shape[0], rank, device=base.device))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.base.T + (x @ self.lora_a.T) @ self.lora_b.T * self.scale


class Sampler:
    """Seeded permutation per epoch, addressed by the number of rows already consumed."""

    def __init__(self, config: SmokeConfig) -> None:
        self._config = config
        self._orders: dict[int, list[int]] = {}

    def _order(self, epoch: int) -> list[int]:
        if epoch not in self._orders:
            order = list(range(self._config.rows))
            make_rng(self._config.seed, "smoke", "epoch", str(epoch)).shuffle(order)
            self._orders[epoch] = order
        return self._orders[epoch]

    def take(self, consumed: int, count: int) -> list[int]:
        rows = self._config.rows
        return [self._order((consumed + i) // rows)[(consumed + i) % rows] for i in range(count)]


def training_identity(config: SmokeConfig, fixture: Fixture) -> dict[str, Any]:
    return {
        "stage": "smoke",
        "config": config.model_dump(mode="json"),
        "data": {"sha256": fixture.digest, "rows": len(fixture.row_ids)},
        "effective_batch": config.rows_per_update,
    }


class SmokeTrainer:
    def __init__(self, config: SmokeConfig, device: str = "cpu") -> None:
        torch.manual_seed(config.seed)
        random.seed(config.seed)
        self.config = config
        self.device = torch.device(device)
        self.fixture = Fixture(config)
        self.sampler = Sampler(config)
        self._inputs = self.fixture.tensor("inputs", self.device)
        base = self.fixture.tensor("base", self.device)
        target_b = self.fixture.tensor("target_b", self.device)
        self._target = base + target_b @ self.fixture.tensor("target_a", self.device)
        self.model = LoRALinear(base, self.fixture.tensor("lora_a", self.device), config.alpha)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            foreach=False,
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, self._factor)
        self.step = 0
        self.consumed = 0

    def _factor(self, step: int) -> float:
        warmup, total = self.config.warmup_steps, self.config.steps
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, 1.0 - (step - warmup) / max(1, total - warmup))

    @property
    def identity(self) -> dict[str, Any]:
        return training_identity(self.config, self.fixture)

    def update(self, on_microbatch: Callable[[int, int], None] | None = None) -> dict[str, Any]:
        """Run one optimizer update. Counters move only after the optimizer has stepped."""
        config = self.config
        self.optimizer.zero_grad(set_to_none=True)
        learning_rate = self.optimizer.param_groups[0]["lr"]
        used: list[int] = []
        total = 0.0
        for index in range(config.accumulation):
            batch = self.sampler.take(self.consumed + len(used), config.micro_batch)
            x = self._inputs[batch]
            noise = torch.randint(-SCALE, SCALE, x.shape).to(self.device) / SCALE
            predicted = self.model(x + config.noise * noise)
            loss = torch.mean((predicted - x @ self._target.T) ** 2) / config.accumulation
            loss.backward()
            total += loss.item()
            used += batch
            if on_microbatch:
                on_microbatch(self.step + 1, index)
        self.optimizer.step()
        self.scheduler.step()
        self.step += 1
        self.consumed += len(used)
        return {
            "update": self.step,
            "input_ids": [self.fixture.row_ids[i] for i in used],
            "lr": learning_rate,
            "loss": total,
        }

    def position(self) -> Position:
        rows = self.config.rows
        return Position(self.step, self.consumed % rows, self.consumed // rows)

    def save(self, directory: Path) -> list[str]:
        """Write adapter and training state. Returns the files that hold random state."""
        state = directory / "training_state"
        (directory / "adapter").mkdir(parents=True)
        state.mkdir()
        adapter = {k: v.detach().cpu().contiguous() for k, v in self.model.named_parameters()}
        save_file(adapter, directory / "adapter" / "adapter_model.safetensors")
        optimizer = self.optimizer.state_dict()
        tensors = {
            f"{index}.{key}": value.detach().cpu().contiguous()
            for index, slots in optimizer["state"].items()
            for key, value in slots.items()
        }
        save_file(tensors, state / "optimizer.safetensors")
        _write_json(state / "optimizer.json", {"param_groups": optimizer["param_groups"]})
        _write_json(state / "scheduler.json", self.scheduler.state_dict())
        rng = {"torch_cpu": torch.get_rng_state()}
        if self.device.type == "cuda":
            rng["torch_cuda"] = torch.cuda.get_rng_state(self.device)
        save_file(rng, state / "rng.safetensors")
        version, words, gauss = random.getstate()
        _write_json(state / "rng.json", {"python": [version, list(words), gauss]})
        _write_json(
            directory / "trainer_state.json",
            {
                "global_step": self.step,
                "max_steps": self.config.steps,
                "consumed_rows": self.consumed,
                "scaler": None,
            },
        )
        return ["training_state/rng.json", "training_state/rng.safetensors"]

    def load(self, directory: Path) -> None:
        state = directory / "training_state"
        adapter = load_file(directory / "adapter" / "adapter_model.safetensors")
        with torch.no_grad():
            for name, parameter in self.model.named_parameters():
                parameter.copy_(adapter[name])
        slots: dict[int, dict[str, torch.Tensor]] = {}
        for name, value in load_file(state / "optimizer.safetensors").items():
            index, key = name.split(".", 1)
            slots.setdefault(int(index), {})[key] = value
        groups = json.loads((state / "optimizer.json").read_text("utf-8"))["param_groups"]
        for group in groups:
            group["betas"] = tuple(group["betas"])
        self.optimizer.load_state_dict({"state": slots, "param_groups": groups})
        self.scheduler.load_state_dict(json.loads((state / "scheduler.json").read_text("utf-8")))
        rng = load_file(state / "rng.safetensors")
        torch.set_rng_state(rng["torch_cpu"])
        if self.device.type == "cuda" and "torch_cuda" in rng:
            torch.cuda.set_rng_state(rng["torch_cuda"], self.device)
        version, words, gauss = json.loads((state / "rng.json").read_text("utf-8"))["python"]
        random.setstate((version, tuple(words), gauss))
        saved = json.loads((directory / "trainer_state.json").read_text("utf-8"))
        self.step = saved["global_step"]
        self.consumed = saved["consumed_rows"]


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False), "utf-8")


class StopFlag:
    """Turns a termination signal into a request that the loop honours at the next boundary."""

    def __init__(self) -> None:
        self.requested = False

    def install(self) -> None:
        signal.signal(signal.SIGTERM, self._handle)

    def _handle(self, signum: int, frame: object) -> None:
        self.requested = True


def run_smoke(
    config: SmokeConfig,
    store: CheckpointStore,
    *,
    attempt_id: str,
    output_dir: Path,
    resume: bool,
    device: str = "cpu",
    stop_after_checkpoint: int | None = None,
    stop: StopFlag | None = None,
    on_microbatch: Callable[[int, int], None] | None = None,
) -> int:
    """Train to config.steps, or stop early with a complete checkpoint. Returns an exit code."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stop = stop or StopFlag()
    trainer = SmokeTrainer(config, device)
    restored: Restored | None = None
    if resume:
        restored = restore_latest(store, output_dir / "restored", trainer.identity)
    elif any(path.startswith("checkpoints/") for path in store.list_files()):
        raise RuntimeError("this run already has checkpoints; pass --resume or use a new run ID")
    if restored:
        trainer.load(restored.directory)
    writer = CheckpointWriter(
        store, attempt_id=attempt_id, identity=trainer.identity, restored=restored
    )
    started_at = saved_at = trainer.step
    revision = restored.revision if restored else None

    def progress() -> None:
        partial = output_dir / ".progress.json"
        _write_json(
            partial,
            {
                "parent_revision": restored.revision if restored else None,
                "first_step": started_at,
                "last_step": trainer.step,
                "checkpoint_step": saved_at,
                "checkpoint_revision": revision,
                "data_sha256": trainer.fixture.digest,
                "training_identity_sha256": digest(trainer.identity),
            },
        )
        partial.replace(output_dir / "progress.json")

    def save() -> None:
        nonlocal saved_at, revision
        directory = output_dir / f"step-{trainer.step:06d}"
        rng_files = trainer.save(directory)
        revision = writer.save(directory, trainer.position(), rng_files)
        saved_at = trainer.step
        progress()

    progress()
    if trainer.step < config.steps and not stop.requested:
        writer.begin(trainer.step)
    milestones = frozenset(config.milestones) | {config.steps}
    with open(output_dir / "trace.jsonl", "a", encoding="utf-8") as trace:
        while trainer.step < config.steps:
            if stop.requested:
                if trainer.step > saved_at:
                    save()
                return INTERRUPTED
            trace.write(json.dumps(trainer.update(on_microbatch), sort_keys=True) + "\n")
            trace.flush()
            progress()
            if should_save(trainer.step, config.save_every, milestones):
                save()
                if trainer.step == stop_after_checkpoint:
                    return PLANNED_STOP
    return DONE
