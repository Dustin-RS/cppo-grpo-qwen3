"""Wall-clock and GPU-memory instrumentation for TRL's GRPO trainer.

``ProfiledGRPOTrainer`` does not change the algorithm. It only measures where the time
of a training run goes (generation, scoring, policy update) and the peak GPU memory of
the rollout and update phases, which is what the GRPO vs CPPO comparison needs.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import torch
from trl.trainer.grpo_trainer import GRPOTrainer

_MIB = float(2**20)


def _now() -> float:
    """Return a timestamp after pending CUDA work has finished."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def _reset_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _peak_mib() -> tuple[float, float]:
    """Return the peak (allocated, reserved) CUDA memory in MiB since the last reset."""
    if not torch.cuda.is_available():
        return 0.0, 0.0
    return torch.cuda.max_memory_allocated() / _MIB, torch.cuda.max_memory_reserved() / _MIB


@dataclass
class PhaseStats:
    """Accumulated cost of a training run, split by phase."""

    generation_seconds: float = 0.0
    scoring_seconds: float = 0.0
    update_seconds: float = 0.0
    rollout_peak_mib: float = 0.0
    update_peak_mib: float = 0.0
    reserved_peak_mib: float = 0.0
    rollouts: int = 0
    questions: int = 0
    completions_generated: int = 0
    completions_kept: int = 0
    backward_passes: int = 0

    def as_dict(self) -> dict[str, float]:
        """Return the stats, including the overall peak memory, as a plain dict."""
        stats: dict[str, float] = asdict(self)
        stats["peak_memory_mib"] = max(self.rollout_peak_mib, self.update_peak_mib)
        return stats


class ProfiledGRPOTrainer(GRPOTrainer):
    """``GRPOTrainer`` with per-phase timers and peak-memory tracking."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.phase_stats = PhaseStats()
        self._rollout_seconds_in_step = 0.0

    @property
    def group_size(self) -> int:
        """Number of completions sampled per question (``G``)."""
        return int(self.num_generations or 0)

    @property
    def is_training(self) -> bool:
        """Whether the policy is in training mode (rollouts feed an update)."""
        return bool(self.model is not None and self.model.training)

    def _generate(self, prompts: list[Any]) -> Any:
        start = _now()
        output = super()._generate(prompts)
        if self.is_training:
            self.phase_stats.generation_seconds += _now() - start
        return output

    def _rollout(self, inputs: list[dict[str, Any]]) -> dict[str, Any]:
        """Sample, score and (in subclasses) post-process one rollout batch."""
        batch: dict[str, Any] = super()._generate_and_score_completions(inputs)
        return batch

    def _generate_and_score_completions(self, inputs: list[dict[str, Any]]) -> dict[str, Any]:
        if not self.is_training:
            return self._rollout(inputs)
        stats = self.phase_stats
        _reset_peak()
        generation_before = stats.generation_seconds
        start = _now()
        batch = self._rollout(inputs)
        elapsed = _now() - start
        allocated, reserved = _peak_mib()
        stats.scoring_seconds += elapsed - (stats.generation_seconds - generation_before)
        stats.rollout_peak_mib = max(stats.rollout_peak_mib, allocated)
        stats.reserved_peak_mib = max(stats.reserved_peak_mib, reserved)
        stats.rollouts += 1
        stats.questions += len(inputs) // self.group_size
        stats.completions_generated += len(inputs)
        stats.completions_kept += int(batch["advantages"].size(0))
        self._rollout_seconds_in_step += elapsed
        _reset_peak()
        return batch

    def training_step(self, model: Any, inputs: Any, num_items_in_batch: Any = None) -> Any:
        stats = self.phase_stats
        _reset_peak()
        self._rollout_seconds_in_step = 0.0
        start = _now()
        output = super().training_step(model, inputs, num_items_in_batch)
        elapsed = _now() - start
        allocated, reserved = _peak_mib()
        stats.update_seconds += elapsed - self._rollout_seconds_in_step
        stats.update_peak_mib = max(stats.update_peak_mib, allocated)
        stats.reserved_peak_mib = max(stats.reserved_peak_mib, reserved)
        stats.backward_passes += 1
        return output
