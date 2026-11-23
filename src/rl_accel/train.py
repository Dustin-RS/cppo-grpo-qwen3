"""Post-training entry point: ``python -m rl_accel.train --method {grpo,cppo}``."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl.rewards.accuracy_rewards import accuracy_reward
from trl.trainer.grpo_config import GRPOConfig

from rl_accel.cli import parse_dataclass
from rl_accel.config import BatchPlan, TrainArguments, plan_batches
from rl_accel.cppo import CPPOTrainer
from rl_accel.data import load_train_dataset
from rl_accel.profiling import ProfiledGRPOTrainer

METRICS_FILE = "train_metrics.json"
FINAL_MODEL_DIR = "final"


def parse_args(argv: Sequence[str] | None = None) -> TrainArguments:
    """Parse the command line into :class:`TrainArguments`."""
    return parse_dataclass(TrainArguments, argv)


def resolve_amp(mode: str) -> tuple[bool, bool]:
    """Return the ``(fp16, bf16)`` trainer flags for a mixed-precision mode."""
    if mode == "auto":
        if not torch.cuda.is_available():
            mode = "none"
        elif torch.cuda.is_bf16_supported(including_emulation=False):
            mode = "bf16"
        else:
            mode = "fp16"
    return mode == "fp16", mode == "bf16"


def build_config(args: TrainArguments, plan: BatchPlan) -> GRPOConfig:
    """Build the TRL configuration shared by the GRPO and CPPO pipelines."""
    fp16, bf16 = resolve_amp(args.amp)
    return GRPOConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=plan.per_device_train_batch_size,
        steps_per_generation=plan.steps_per_generation,
        gradient_accumulation_steps=plan.gradient_accumulation_steps,
        max_steps=plan.max_steps,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        chat_template_kwargs={"enable_thinking": args.enable_thinking},
        learning_rate=args.learning_rate,
        lr_scheduler_type="constant",
        beta=args.beta,
        loss_type=args.loss_type,
        use_vllm=args.use_vllm,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        fp16=fp16,
        bf16=bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        logging_steps=args.logging_steps,
        save_strategy="no",
        report_to=args.report_to,
        seed=args.seed,
    )


def build_trainer(args: TrainArguments, plan: BatchPlan) -> ProfiledGRPOTrainer:
    """Create the trainer of the requested method."""
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=torch.float32)
    dataset = load_train_dataset(
        args.dataset_name, args.dataset_config, args.num_train_questions, args.seed
    )
    common: dict[str, Any] = {
        "model": model,
        "reward_funcs": accuracy_reward,
        "args": build_config(args, plan),
        "train_dataset": dataset,
        "processing_class": tokenizer,
    }
    if args.use_lora:
        from peft import LoraConfig  # pylint: disable=import-outside-toplevel

        common["peft_config"] = LoraConfig(
            r=args.lora_rank,
            lora_alpha=2 * args.lora_rank,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        )
    if args.method == "cppo":
        return CPPOTrainer(
            pruning_rate=args.pruning_rate, pruning_metric=args.pruning_metric, **common
        )
    return ProfiledGRPOTrainer(**common)


def _tail_mean(history: list[dict[str, Any]], key: str, fraction: float = 0.2) -> float | None:
    values = [float(entry[key]) for entry in history if key in entry]
    if not values:
        return None
    tail = values[-max(1, round(len(values) * fraction)) :]
    return sum(tail) / len(tail)


def collect_metrics(
    args: TrainArguments, plan: BatchPlan, trainer: ProfiledGRPOTrainer, runtime: float
) -> dict[str, Any]:
    """Gather everything the report needs about a finished training run."""
    history: list[dict[str, Any]] = list(trainer.state.log_history)
    return {
        "method": args.method,
        "pruning_rate": args.pruning_rate if args.method == "cppo" else 0.0,
        "allocation": args.method == "cppo" and args.allocation,
        "arguments": asdict(args),
        "batch_plan": asdict(plan),
        "optimizer_steps": trainer.state.global_step,
        "train_runtime_seconds": runtime,
        "phases": trainer.phase_stats.as_dict(),
        "final_reward": _tail_mean(history, "reward"),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "log_history": history,
    }


def save_model(trainer: ProfiledGRPOTrainer, output_dir: Path) -> Path:
    """Save the trained policy (LoRA adapters merged) next to its tokenizer."""
    final_dir = output_dir / FINAL_MODEL_DIR
    model = trainer.accelerator.unwrap_model(trainer.model)
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()
    model.save_pretrained(final_dir)
    if trainer.processing_class is not None:
        trainer.processing_class.save_pretrained(final_dir)
    return final_dir


def main(argv: Sequence[str] | None = None) -> None:
    """Run one GRPO or CPPO training experiment."""
    args = parse_args(argv)
    set_seed(args.seed)
    plan = plan_batches(args)
    print(f"[rl_accel] method={args.method} plan={plan}")
    trainer = build_trainer(args, plan)

    start = time.perf_counter()
    trainer.train()
    runtime = time.perf_counter() - start

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = collect_metrics(args, plan, trainer, runtime)
    (output_dir / METRICS_FILE).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    final_dir = save_model(trainer, output_dir)
    phases = metrics["phases"]
    print(
        f"[rl_accel] done in {runtime:.1f}s "
        f"(generation {phases['generation_seconds']:.1f}s, "
        f"update {phases['update_seconds']:.1f}s, "
        f"peak {phases['peak_memory_mib']:.0f} MiB); model saved to {final_dir}"
    )


if __name__ == "__main__":
    main()
