"""Experiment configuration and batch geometry shared by GRPO and CPPO runs."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


def _help(text: str) -> dict[str, str]:
    return {"help": text}


@dataclass
class TrainArguments:
    """Command line arguments of ``python -m rl_accel.train``."""

    method: str = field(
        default="grpo", metadata={"choices": ["grpo", "cppo"], "help": "Algorithm to run."}
    )
    model_name: str = field(default="Qwen/Qwen3-0.6B", metadata=_help("Model id or local path."))
    dataset_name: str = field(
        default="open-r1/DAPO-Math-17k-Processed",
        metadata=_help("Hub dataset id, or a local .json/.jsonl file with prompt/solution."),
    )
    dataset_config: str = field(default="en", metadata=_help("Dataset subset: all, en or cn."))
    output_dir: str = field(default="runs/grpo", metadata=_help("Where to write the run."))
    num_train_questions: int = field(
        default=512, metadata=_help("Rollout budget: questions sampled during training.")
    )
    num_generations: int = field(default=8, metadata=_help("Group size G."))
    update_batch_size: int = field(
        default=4, metadata=_help("Completions per backward pass (sets update-phase memory).")
    )
    gradient_accumulation_steps: int = field(
        default=8, metadata=_help("Backward passes per optimizer step (before CPPO scaling).")
    )
    rollout_batch_size: int = field(
        default=16, metadata=_help("Completions sampled per generate call (sets rollout memory).")
    )
    max_completion_length: int = field(default=512, metadata=_help("Max new tokens per rollout."))
    learning_rate: float = field(default=2e-6, metadata=_help("AdamW learning rate."))
    beta: float = field(default=0.0, metadata=_help("KL coefficient to the reference policy."))
    loss_type: str = field(default="grpo", metadata=_help("TRL loss normalisation."))
    temperature: float = field(default=1.0, metadata=_help("Rollout sampling temperature."))
    enable_thinking: bool = field(default=False, metadata=_help("Qwen3 thinking mode."))
    pruning_rate: float = field(default=0.5, metadata=_help("CPPO pruning rate P in [0, 1)."))
    pruning_metric: str = field(
        default="abs",
        metadata={"choices": ["abs", "random"], "help": "CPPO: keep by |advantage| or randomly."},
    )
    allocation: bool = field(
        default=True, metadata=_help("CPPO dynamic completion allocation (refill with questions).")
    )
    use_vllm: bool = field(default=False, metadata=_help("Rollout acceleration with vLLM."))
    vllm_gpu_memory_utilization: float = field(
        default=0.3, metadata=_help("GPU share given to the colocated vLLM engine.")
    )
    use_lora: bool = field(default=False, metadata=_help("Train LoRA adapters (low VRAM)."))
    lora_rank: int = field(default=16, metadata=_help("LoRA rank."))
    gradient_checkpointing: bool = field(default=False, metadata=_help("Trade speed for VRAM."))
    amp: str = field(
        default="auto",
        metadata={"choices": ["auto", "none", "fp16", "bf16"], "help": "Mixed precision mode."},
    )
    seed: int = field(default=42, metadata=_help("Random seed."))
    logging_steps: int = field(default=1, metadata=_help("Log every N optimizer steps."))
    report_to: str = field(default="none", metadata=_help("Trainer reporting integration."))


@dataclass(frozen=True)
class BatchPlan:
    """How one experiment maps onto TRL's batching arguments."""

    per_device_train_batch_size: int
    steps_per_generation: int
    gradient_accumulation_steps: int
    kept_per_group: int
    questions_per_optimizer_step: int
    max_steps: int


def kept_per_group(num_generations: int, pruning_rate: float) -> int:
    """Return k = floor(G * (1 - P)), the completions each question keeps."""
    if not 0.0 <= pruning_rate < 1.0:
        raise ValueError(f"pruning_rate must be in [0, 1), got {pruning_rate}")
    kept = math.floor(num_generations * (1.0 - pruning_rate) + 1e-9)
    if kept < 1:
        raise ValueError(
            f"pruning_rate={pruning_rate} keeps no completion out of {num_generations}"
        )
    return kept


def _require_multiple(value: int, divisor: int, message: str) -> int:
    if divisor <= 0 or value % divisor != 0 or value < divisor:
        raise ValueError(f"{message} (got {value} and {divisor})")
    return value // divisor


def plan_batches(args: TrainArguments) -> BatchPlan:
    """Translate the experiment arguments into TRL batch sizes.

    The update micro-batch (``update_batch_size`` completions per backward pass) and the
    rollout batch (``rollout_batch_size`` completions per generate call) are the same for
    GRPO and CPPO, so both phases have the same memory footprint. With CPPO only
    ``k`` of ``G`` completions survive, hence TRL's ``per_device_train_batch_size`` (which
    counts *generated* completions per step) is scaled by ``G / k``.

    * allocation on: the accumulation window is unchanged, so every optimizer step is
      refilled with completions of ``G / k`` times more questions;
    * allocation off: the window shrinks by ``k / G``, every optimizer step sees the same
      questions as GRPO but only backpropagates through the kept completions.
    """
    group = args.num_generations
    kept = kept_per_group(group, args.pruning_rate) if args.method == "cppo" else group
    accumulation = args.gradient_accumulation_steps
    generated_per_step = _require_multiple(
        args.update_batch_size * group, kept, "update_batch_size * G must be divisible by k"
    )
    if args.method == "cppo" and not args.allocation:
        accumulation = _require_multiple(
            accumulation * kept, group, "gradient_accumulation_steps * k must be divisible by G"
        )
    _require_multiple(args.rollout_batch_size, group, "rollout_batch_size must be a multiple of G")
    steps_per_generation = _require_multiple(
        args.rollout_batch_size,
        generated_per_step,
        "rollout_batch_size must be a multiple of update_batch_size * G / k",
    )
    rollouts_per_step = _require_multiple(
        accumulation,
        steps_per_generation,
        "the accumulation window must contain whole rollouts",
    )
    questions = rollouts_per_step * args.rollout_batch_size // group
    return BatchPlan(
        per_device_train_batch_size=generated_per_step,
        steps_per_generation=steps_per_generation,
        gradient_accumulation_steps=accumulation,
        kept_per_group=kept,
        questions_per_optimizer_step=questions,
        max_steps=max(1, math.ceil(args.num_train_questions / questions)),
    )
