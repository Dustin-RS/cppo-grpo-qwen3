"""Completion Pruning Policy Optimization (CPPO) on top of TRL's GRPO trainer.

CPPO (Lin et al., 2025, arXiv:2503.22342) observes that a completion's contribution to
the GRPO policy gradient is governed by its advantage, which is known right after the
rollout and before any gradient computation. For each question it therefore keeps only
the ``k = floor(G * (1 - P))`` completions with the largest absolute advantage and
skips the policy (and reference) forward and backward passes of the others.

The dynamic completion allocation of the paper, which refills the freed update capacity
with kept completions of new questions, is expressed through the batch geometry in
:func:`rl_accel.config.plan_batches`; this module implements the pruning itself.
"""

from __future__ import annotations

from typing import Any

import torch

from rl_accel.config import kept_per_group
from rl_accel.profiling import ProfiledGRPOTrainer

PRUNING_METRICS = ("abs", "random")


def select_completions(
    advantages: torch.Tensor,
    num_generations: int,
    keep: int,
    metric: str = "abs",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Return the indices of the completions that survive pruning.

    Args:
        advantages: Tensor of shape ``(Q * G,)`` where the ``G`` completions of a question
            are contiguous.
        num_generations: Group size ``G``.
        keep: Completions kept per question, ``k``.
        metric: ``"abs"`` keeps the largest ``|A|`` (CPPO); ``"random"`` keeps a uniform
            subset (ablation baseline).
        generator: Random generator used by the ``"random"`` metric.

    Returns:
        Sorted flat indices of shape ``(Q * k,)``; the kept completions of a question stay
        contiguous and in their original order.
    """
    if metric not in PRUNING_METRICS:
        raise ValueError(f"Unknown pruning metric {metric!r}, expected one of {PRUNING_METRICS}")
    if advantages.ndim != 1 or advantages.numel() % num_generations != 0:
        raise ValueError(
            f"advantages must be flat with whole groups of {num_generations}, "
            f"got shape {tuple(advantages.shape)}"
        )
    if not 1 <= keep <= num_generations:
        raise ValueError(f"keep must be in [1, {num_generations}], got {keep}")
    grouped = advantages.detach().float().view(-1, num_generations)
    if metric == "abs":
        scores = grouped.abs()
    else:
        scores = torch.rand(grouped.shape, generator=generator).to(grouped.device)
    kept = scores.topk(keep, dim=1).indices.sort(dim=1).values
    offsets = torch.arange(grouped.size(0), device=grouped.device).unsqueeze(1) * num_generations
    return (kept + offsets).reshape(-1)


def prune_batch(batch: dict[str, Any], keep_indices: torch.Tensor) -> dict[str, Any]:
    """Keep the rows ``keep_indices`` of every per-completion entry of a rollout batch."""
    size = batch["advantages"].size(0)
    positions = keep_indices.tolist()
    pruned: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor) and value.ndim > 0 and value.size(0) == size:
            pruned[key] = value[keep_indices.to(value.device)]
        elif isinstance(value, list) and len(value) == size:
            pruned[key] = [value[position] for position in positions]
        else:
            pruned[key] = value
    return pruned


class CPPOTrainer(ProfiledGRPOTrainer):
    """GRPO trainer that prunes low-|advantage| completions before the policy update.

    Args:
        pruning_rate: Fraction ``P`` of each group that is dropped.
        pruning_metric: ``"abs"`` (CPPO) or ``"random"`` (ablation).

    All other arguments are forwarded to ``GRPOTrainer``. TRL's
    ``per_device_train_batch_size`` counts generated completions, so the update
    micro-batch holds ``per_device_train_batch_size * k / G`` completions.
    """

    def __init__(
        self, *args: Any, pruning_rate: float, pruning_metric: str = "abs", **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)
        if self.accelerator.num_processes > 1:
            raise NotImplementedError(
                "CPPOTrainer prunes per question on one device; multi-process training "
                "splits a question's group across processes and is not supported."
            )
        if pruning_metric not in PRUNING_METRICS:
            raise ValueError(f"Unknown pruning metric {pruning_metric!r}")
        self.pruning_metric = pruning_metric
        self.kept_per_group = kept_per_group(self.group_size, pruning_rate)
        kept_batch = self.args.per_device_train_batch_size * self.kept_per_group
        if kept_batch % self.group_size != 0:
            raise ValueError(
                "per_device_train_batch_size * k must be divisible by num_generations so "
                "that every update micro-batch has the same size."
            )
        self._prune_generator = torch.Generator().manual_seed(self.args.seed)

    def _reference_logps(self, batch: dict[str, Any]) -> torch.Tensor:
        """Per-token log-probabilities of the kept completions under the reference model."""
        input_ids = torch.cat([batch["prompt_ids"], batch["completion_ids"]], dim=1)
        attention_mask = torch.cat([batch["prompt_mask"], batch["completion_mask"]], dim=1)
        with torch.no_grad():
            logps, _, _ = self._get_per_token_logps_and_entropies(
                self.ref_model,
                input_ids,
                attention_mask,
                batch["completion_ids"].size(1),
                batch_size=self.args.per_device_train_batch_size,
            )
        return logps

    def _rollout(self, inputs: list[dict[str, Any]]) -> dict[str, Any]:
        if not self.is_training or self.kept_per_group == self.group_size:
            return super()._rollout(inputs)

        # The reference forward pass is only needed for kept completions, so it is
        # postponed until after pruning instead of being run on the whole group.
        beta = self.beta
        defer_reference = beta != 0.0 and self.ref_model is not None
        if defer_reference:
            self.beta = 0.0
        try:
            batch = super()._rollout(inputs)
        finally:
            self.beta = beta

        advantages = batch["advantages"]
        keep_indices = select_completions(
            advantages,
            self.group_size,
            self.kept_per_group,
            metric=self.pruning_metric,
            generator=self._prune_generator,
        )
        pruned = prune_batch(batch, keep_indices)

        loss_mask = pruned["completion_mask"]
        if "tool_mask" in pruned:
            loss_mask = loss_mask * pruned["tool_mask"]
        pruned["num_items_in_batch"] = self.accelerator.gather(loss_mask.sum()).sum()
        if defer_reference:
            pruned["ref_per_token_logps"] = self._reference_logps(pruned)

        total_signal = advantages.abs().sum().item()
        kept_signal = pruned["advantages"].abs().sum().item()
        metrics = self._metrics["train"]
        metrics["cppo/kept_fraction"].append(self.kept_per_group / self.group_size)
        metrics["cppo/kept_abs_advantage_share"].append(
            kept_signal / total_signal if total_signal > 0 else 1.0
        )
        return pruned
