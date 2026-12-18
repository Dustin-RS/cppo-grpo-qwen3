"""Run the whole study with one command: ``python -m rl_accel.pipeline``.

Trains GRPO and GRPO + CPPO, evaluates the base and trained models and builds the report
tables. Every step runs in its own process and writes its console output to
``<runs_dir>/logs``; finished steps are skipped on a re-run. When a training step runs out
of GPU memory, the pipeline moves to a smaller memory level and retrains *all* methods
with it, so that their time and memory stay comparable.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch

from rl_accel.cli import parse_dataclass

OOM_MARKERS = ("out of memory", "OutOfMemoryError")
# (update batch, rollout batch, evaluation batch) per memory level.
MEMORY_LEVELS = ((4, 16, 16), (2, 8, 8), (1, 8, 4))
BACKWARD_COMPLETIONS_PER_STEP = 32


@dataclass
class PipelineArguments:
    """Command line arguments of ``python -m rl_accel.pipeline``."""

    runs_dir: str = field(default="runs", metadata={"help": "Output directory."})
    model_name: str = field(default="Qwen/Qwen3-0.6B", metadata={"help": "Base model."})
    num_train_questions: int = field(default=256, metadata={"help": "Questions per run."})
    pruning_rates: str = field(default="0.5,0.75", metadata={"help": "CPPO pruning rates."})
    max_completion_length: int = field(default=384, metadata={"help": "Tokens per rollout."})
    learning_rate: float = field(default=5e-5, metadata={"help": "LoRA learning rate."})
    full_finetune: bool = field(default=False, metadata={"help": "Train all weights, no LoRA."})
    memory_level: int = field(
        default=-1, metadata={"help": "0 (16 GB), 1 (8 GB), 2 (smaller); -1 picks by GPU."}
    )
    eval_limit: int = field(default=100, metadata={"help": "Documents per lm_eval task."})
    eval_max_gen_toks: int = field(default=512, metadata={"help": "Tokens per eval answer."})
    skip_eval: bool = field(default=False, metadata={"help": "Only train and report."})
    seed: int = field(default=42, metadata={"help": "Random seed."})


def detect_memory_level() -> int:
    """Pick a memory level from the total memory of the first GPU."""
    if not torch.cuda.is_available():
        return 2
    gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    if gib >= 14:
        return 0
    return 1 if gib >= 7 else 2


def run_step(name: str, command: list[str], log_dir: Path) -> bool:
    """Run ``command``, mirror its output to ``<log_dir>/<name>.log``; return success."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}.log"
    print(f"[pipeline] {name}: {' '.join(command)}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                sys.stdout.write(line)
                log.write(line)
                log.flush()
        code = process.returncode
    print(f"[pipeline] {name}: exit code {code}, log in {log_path}", flush=True)
    return code == 0


def ran_out_of_memory(log_path: Path) -> bool:
    """Tell whether a step log ends with a CUDA out-of-memory error."""
    if not log_path.is_file():
        return False
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-20000:]
    return any(marker in tail for marker in OOM_MARKERS)


def train_command(args: PipelineArguments, level: int, method: str, rate: float) -> list[str]:
    """Build the training command of one run at a memory level."""
    update_batch, rollout_batch, _ = MEMORY_LEVELS[level]
    name = "grpo" if method == "grpo" else f"cppo_p{rate:g}"
    command = [
        sys.executable,
        "-m",
        "rl_accel.train",
        f"--method={method}",
        f"--output_dir={Path(args.runs_dir) / name}",
        f"--model_name={args.model_name}",
        f"--num_train_questions={args.num_train_questions}",
        f"--update_batch_size={update_batch}",
        f"--gradient_accumulation_steps={BACKWARD_COMPLETIONS_PER_STEP // update_batch}",
        f"--rollout_batch_size={rollout_batch}",
        f"--max_completion_length={args.max_completion_length}",
        f"--learning_rate={args.learning_rate}",
        f"--seed={args.seed}",
    ]
    if method == "cppo":
        command.append(f"--pruning_rate={rate}")
    if not args.full_finetune:
        command.append("--use_lora")
    return command


def is_trained(run_dir: Path, args: PipelineArguments, level: int) -> bool:
    """Tell whether ``run_dir`` holds a finished run made with the current settings."""
    metrics_path = run_dir / "train_metrics.json"
    if not metrics_path.is_file() or not (run_dir / "final").is_dir():
        return False
    stored = json.loads(metrics_path.read_text(encoding="utf-8"))["arguments"]
    expected = {
        "update_batch_size": MEMORY_LEVELS[level][0],
        "rollout_batch_size": MEMORY_LEVELS[level][1],
        "num_train_questions": args.num_train_questions,
        "max_completion_length": args.max_completion_length,
    }
    return all(stored.get(key) == value for key, value in expected.items())


def train_all(args: PipelineArguments, level: int, rates: Sequence[float]) -> int:
    """Train every method, lowering the memory level on out-of-memory errors."""
    runs_dir = Path(args.runs_dir)
    methods = [("grpo", 0.0)] + [("cppo", rate) for rate in rates]
    while True:
        print(f"[pipeline] training at memory level {level}: {MEMORY_LEVELS[level]}", flush=True)
        out_of_memory = False
        for method, rate in methods:
            name = "grpo" if method == "grpo" else f"cppo_p{rate:g}"
            if is_trained(runs_dir / name, args, level):
                print(f"[pipeline] train_{name}: already done, skipping", flush=True)
                continue
            step = f"train_{name}"
            if run_step(step, train_command(args, level, method, rate), runs_dir / "logs"):
                continue
            if not ran_out_of_memory(runs_dir / "logs" / f"{step}.log"):
                raise RuntimeError(f"{step} failed, see {runs_dir / 'logs' / (step + '.log')}")
            out_of_memory = True
            break
        if not out_of_memory:
            return level
        if level + 1 >= len(MEMORY_LEVELS):
            raise RuntimeError("Out of GPU memory even at the smallest memory level.")
        level += 1
        print("[pipeline] out of GPU memory: retraining all methods at a smaller level")


def evaluate_all(args: PipelineArguments, level: int, rates: Sequence[float]) -> None:
    """Evaluate the base model and every trained model (resumable per task)."""
    runs_dir = Path(args.runs_dir)
    models = {"base": args.model_name, "grpo": str(runs_dir / "grpo" / "final")}
    for rate in rates:
        models[f"cppo_p{rate:g}"] = str(runs_dir / f"cppo_p{rate:g}" / "final")
    for name, model_path in models.items():
        command = [
            sys.executable,
            "-m",
            "rl_accel.evaluate",
            f"--model_path={model_path}",
            f"--output_dir={runs_dir / name / 'eval'}",
            f"--batch_size={MEMORY_LEVELS[level][2]}",
            f"--max_gen_toks={args.eval_max_gen_toks}",
            f"--limit={args.eval_limit}",
        ]
        if not run_step(f"eval_{name}", command, runs_dir / "logs"):
            raise RuntimeError(f"eval_{name} failed, see {runs_dir / 'logs'}")


def main(argv: Sequence[str] | None = None) -> None:
    """Run training, evaluation and reporting."""
    args = parse_dataclass(PipelineArguments, argv)
    rates = [float(rate) for rate in args.pruning_rates.split(",") if rate.strip()]
    level = detect_memory_level() if args.memory_level < 0 else args.memory_level
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[pipeline] device: {device}, memory level {level}", flush=True)

    level = train_all(args, level, rates)
    if not args.skip_eval:
        evaluate_all(args, level, rates)
    report = [sys.executable, "-m", "rl_accel.report", f"--runs_dir={args.runs_dir}"]
    run_step("report", report, Path(args.runs_dir) / "logs")
    print("[pipeline] finished", flush=True)


if __name__ == "__main__":
    main()
