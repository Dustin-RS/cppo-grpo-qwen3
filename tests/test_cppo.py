"""Tests of the CPPO pruning logic, the batch geometry and both training pipelines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl.trainer.grpo_config import GRPOConfig

from rl_accel import train
from rl_accel.config import TrainArguments, kept_per_group, plan_batches
from rl_accel.cppo import CPPOTrainer, prune_batch, select_completions
from rl_accel.data import load_train_dataset
from rl_accel.profiling import ProfiledGRPOTrainer
from tests.tiny_assets import build_assets


@pytest.fixture(name="assets", scope="module")
def fixture_assets(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Tiny offline model and dataset shared by the pipeline tests."""
    return build_assets(tmp_path_factory.mktemp("assets"))


def digit_reward(completions: list[list[dict[str, str]]], **_: Any) -> list[float]:
    """Toy reward with a non-trivial spread: the number of digits in the completion."""
    return [float(sum(char.isdigit() for char in c[0]["content"])) for c in completions]


@pytest.mark.parametrize(
    ("group", "rate", "expected"),
    [(16, 0.5, 8), (16, 0.75, 4), (16, 0.875, 2), (16, 0.9375, 1), (8, 0.0, 8), (8, 0.6, 3)],
)
def test_kept_per_group(group: int, rate: float, expected: int) -> None:
    """k = floor(G * (1 - P)) reproduces the settings of the paper."""
    assert kept_per_group(group, rate) == expected


def test_kept_per_group_rejects_empty_groups() -> None:
    """Pruning everything is an error."""
    with pytest.raises(ValueError):
        kept_per_group(8, 0.95)
    with pytest.raises(ValueError):
        kept_per_group(8, 1.0)


def test_select_completions_keeps_largest_absolute_advantage() -> None:
    """Both strongly positive and strongly negative completions survive."""
    advantages = torch.tensor([0.1, -2.0, 0.3, 1.5, -0.2, 0.0, 0.9, -1.0])
    kept = select_completions(advantages, num_generations=4, keep=2)
    assert kept.tolist() == [1, 3, 6, 7]


def test_select_completions_random_is_a_valid_subset() -> None:
    """The random ablation keeps k distinct completions of every group."""
    advantages = torch.zeros(12)
    generator = torch.Generator().manual_seed(0)
    kept = select_completions(advantages, 4, 3, metric="random", generator=generator)
    assert kept.shape == (9,)
    assert sorted(set(kept.tolist())) == kept.tolist()
    assert [(index // 4) for index in kept.tolist()] == [0, 0, 0, 1, 1, 1, 2, 2, 2]


def test_select_completions_validates_inputs() -> None:
    """Partial groups and unknown metrics are rejected."""
    with pytest.raises(ValueError):
        select_completions(torch.zeros(7), 4, 2)
    with pytest.raises(ValueError):
        select_completions(torch.zeros(8), 4, 2, metric="largest")


def test_prune_batch_filters_only_per_completion_entries() -> None:
    """Row-aligned tensors and lists are filtered; scalars pass through."""
    batch = {
        "advantages": torch.arange(4.0),
        "completion_ids": torch.arange(8).view(4, 2),
        "names": ["a", "b", "c", "d"],
        "num_items_in_batch": torch.tensor(8),
    }
    pruned = prune_batch(batch, torch.tensor([1, 3]))
    assert pruned["advantages"].tolist() == [1.0, 3.0]
    assert pruned["completion_ids"].tolist() == [[2, 3], [6, 7]]
    assert pruned["names"] == ["b", "d"]
    assert pruned["num_items_in_batch"].item() == 8


def test_plan_batches_matches_documented_geometry() -> None:
    """Update and rollout batches are equal across methods; questions per step differ."""
    grpo = plan_batches(TrainArguments(method="grpo", num_train_questions=64))
    assert (grpo.per_device_train_batch_size, grpo.steps_per_generation) == (4, 4)
    assert (grpo.questions_per_optimizer_step, grpo.max_steps) == (4, 16)

    cppo = plan_batches(TrainArguments(method="cppo", pruning_rate=0.5, num_train_questions=64))
    assert (cppo.per_device_train_batch_size, cppo.steps_per_generation) == (8, 2)
    assert (cppo.gradient_accumulation_steps, cppo.kept_per_group) == (8, 4)
    assert (cppo.questions_per_optimizer_step, cppo.max_steps) == (8, 8)

    pruning_only = plan_batches(
        TrainArguments(method="cppo", pruning_rate=0.75, allocation=False, num_train_questions=64)
    )
    assert (pruning_only.gradient_accumulation_steps, pruning_only.kept_per_group) == (2, 2)
    assert (pruning_only.questions_per_optimizer_step, pruning_only.max_steps) == (4, 16)


def test_plan_batches_rejects_too_small_rollout() -> None:
    """A rollout that cannot fill one update micro-batch after pruning is an error."""
    with pytest.raises(ValueError):
        plan_batches(TrainArguments(method="cppo", pruning_rate=0.875))


def _make_trainer(
    assets: tuple[Path, Path], output_dir: Path, pruning_rate: float | None, beta: float
) -> ProfiledGRPOTrainer:
    model_dir, data_path = assets
    kept = 4 if pruning_rate is None else kept_per_group(4, pruning_rate)
    config = GRPOConfig(
        output_dir=str(output_dir),
        per_device_train_batch_size=2 * 4 // kept,
        steps_per_generation=2,
        gradient_accumulation_steps=2,
        max_steps=2,
        num_generations=4,
        max_completion_length=12,
        beta=beta,
        loss_type="grpo",
        learning_rate=1e-3,
        save_strategy="no",
        report_to="none",
        use_cpu=True,
    )
    common: dict[str, Any] = {
        "model": AutoModelForCausalLM.from_pretrained(model_dir),
        "reward_funcs": digit_reward,
        "args": config,
        "train_dataset": load_train_dataset(str(data_path), "en", 16, seed=0),
        "processing_class": AutoTokenizer.from_pretrained(model_dir),
    }
    if pruning_rate is None:
        return ProfiledGRPOTrainer(**common)
    return CPPOTrainer(pruning_rate=pruning_rate, **common)


@pytest.mark.parametrize("beta", [0.0, 0.04])
def test_cppo_trainer_backpropagates_only_kept_completions(
    assets: tuple[Path, Path], tmp_path: Path, beta: float
) -> None:
    """CPPO generates full groups but trains on k completions per question."""
    trainer = _make_trainer(assets, tmp_path, pruning_rate=0.5, beta=beta)
    seen: list[int] = []
    original = trainer.compute_loss

    def spy(model: Any, inputs: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        seen.append(int(inputs["advantages"].size(0)))
        if beta:
            assert inputs["ref_per_token_logps"].shape == inputs["completion_ids"].shape
        return original(model, inputs, *args, **kwargs)

    trainer.compute_loss = spy  # type: ignore[method-assign]
    trainer.train()

    stats = trainer.phase_stats
    assert trainer.state.global_step == 2
    assert seen == [2, 2, 2, 2]
    assert stats.completions_generated == 16
    assert stats.completions_kept == 8
    assert stats.questions == 4
    assert stats.update_seconds > 0 and stats.generation_seconds > 0
    assert any("cppo/kept_abs_advantage_share" in entry for entry in trainer.state.log_history)


def test_grpo_baseline_trains_on_every_completion(
    assets: tuple[Path, Path], tmp_path: Path
) -> None:
    """The profiled baseline keeps TRL's behaviour: nothing is pruned."""
    trainer = _make_trainer(assets, tmp_path, pruning_rate=None, beta=0.0)
    trainer.train()
    stats = trainer.phase_stats
    assert stats.completions_generated == stats.completions_kept == 8
    assert stats.backward_passes == 4


@pytest.mark.parametrize("method", ["grpo", "cppo"])
def test_training_entry_point_writes_metrics_and_model(
    assets: tuple[Path, Path], tmp_path: Path, method: str
) -> None:
    """``rl_accel.train`` runs end to end and saves a loadable model."""
    model_dir, data_path = assets
    output_dir = tmp_path / method
    train.main(
        [
            f"--method={method}",
            f"--model_name={model_dir}",
            f"--dataset_name={data_path}",
            f"--output_dir={output_dir}",
            "--num_train_questions=8",
            "--num_generations=4",
            "--update_batch_size=2",
            "--gradient_accumulation_steps=4",
            "--rollout_batch_size=8",
            "--max_completion_length=8",
        ]
    )
    metrics = json.loads((output_dir / train.METRICS_FILE).read_text(encoding="utf-8"))
    assert metrics["method"] == method
    assert metrics["phases"]["questions"] == 8
    assert metrics["optimizer_steps"] == (4 if method == "grpo" else 2)
    AutoModelForCausalLM.from_pretrained(output_dir / train.FINAL_MODEL_DIR)
