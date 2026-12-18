"""Evaluation entry point built on lm-evaluation-harness.

``python -m rl_accel.evaluate --model_path runs/grpo/final --output_dir runs/grpo/eval``
runs gsm8k, minerva_math and aime24 one task at a time, checkpoints every finished task
and writes the full harness results together with a compact ``summary.json``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lm_eval
import torch
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager

from rl_accel.cli import parse_dataclass
from rl_accel.config import SYSTEM_PROMPT

SUMMARY_FILE = "summary.json"
RESULTS_FILE = "results.json"
TASKS_DIR = "tasks"
RESULT_KEYS = ("results", "n-samples", "versions")


@dataclass
class EvalArguments:
    """Command line arguments of ``python -m rl_accel.evaluate``."""

    model_path: str = field(default="Qwen/Qwen3-0.6B", metadata={"help": "Model id or path."})
    output_dir: str = field(default="runs/base/eval", metadata={"help": "Where to write results."})
    tasks: str = field(
        default="gsm8k,minerva_math,aime24", metadata={"help": "Comma-separated lm_eval tasks."}
    )
    batch_size: str = field(
        default="16",
        metadata={"help": "lm_eval batch size. Avoid 'auto': it probes at the maximum length."},
    )
    limit: int | None = field(default=None, metadata={"help": "Evaluate N docs per task."})
    max_gen_toks: int = field(default=512, metadata={"help": "Generation budget per answer."})
    dtype: str = field(default="auto", metadata={"help": "Inference dtype (auto: bf16 or fp16)."})
    enable_thinking: bool = field(default=False, metadata={"help": "Qwen3 thinking mode."})
    system_instruction: bool = field(
        default=True, metadata={"help": "Prepend the training system prompt to every request."}
    )
    include_path: str | None = field(
        default=None, metadata={"help": "Directory with additional lm_eval task configs."}
    )
    seed: int = field(default=0, metadata={"help": "Evaluation seed."})


def parse_args(argv: Sequence[str] | None = None) -> EvalArguments:
    """Parse the command line into :class:`EvalArguments`."""
    return parse_dataclass(EvalArguments, argv)


def _numeric_metrics(entry: dict[str, Any]) -> dict[str, float]:
    return {
        name: float(value)
        for name, value in entry.items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and "stderr" not in name
        and name != "sample_len"
    }


def summarize(results: dict[str, Any], tasks: Sequence[str]) -> dict[str, dict[str, float]]:
    """Reduce harness results to one metric dict per requested task.

    A task group without aggregated scores (for example ``minerva_math``) is summarised
    by the sample-weighted mean of its subtasks.
    """
    per_task: dict[str, dict[str, Any]] = results["results"]
    samples: dict[str, dict[str, Any]] = results.get("n-samples", {})
    summary: dict[str, dict[str, float]] = {}
    for task in tasks:
        metrics = _numeric_metrics(per_task.get(task, {}))
        if not metrics:
            totals: dict[str, float] = {}
            weight = 0.0
            for name, entry in per_task.items():
                if not name.startswith(f"{task}_"):
                    continue
                count = float(samples.get(name, {}).get("effective", 1))
                weight += count
                for metric, value in _numeric_metrics(entry).items():
                    totals[metric] = totals.get(metric, 0.0) + count * value
            metrics = {metric: total / weight for metric, total in totals.items()}
        summary[task] = metrics
    return summary


def resolve_dtype(dtype: str) -> str:
    """Pick one inference dtype for every evaluated model (``auto`` depends on the GPU)."""
    if dtype != "auto":
        return dtype
    if not torch.cuda.is_available():
        return "float32"
    return "bfloat16" if torch.cuda.is_bf16_supported(including_emulation=False) else "float16"


def _settings(args: EvalArguments) -> dict[str, Any]:
    """Arguments that change scores; a stored task result is reused only if they match."""
    return {
        "model_path": args.model_path,
        "limit": args.limit,
        "max_gen_toks": args.max_gen_toks,
        "enable_thinking": args.enable_thinking,
        "system_instruction": args.system_instruction,
        "seed": args.seed,
    }


def _load_checkpoint(path: Path, settings: dict[str, Any]) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    stored: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return stored if stored.get("settings") == settings else None


def evaluate_task(model: HFLM, task: str, args: EvalArguments) -> dict[str, Any]:
    """Run one lm_eval task (or task group) and return its serialisable results."""
    results = lm_eval.simple_evaluate(
        model=model,
        tasks=[task],
        limit=args.limit,
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        system_instruction=SYSTEM_PROMPT if args.system_instruction else None,
        gen_kwargs={"max_gen_toks": args.max_gen_toks},
        task_manager=TaskManager(include_path=args.include_path),
        log_samples=False,
        random_seed=args.seed,
        numpy_random_seed=args.seed,
        torch_random_seed=args.seed,
        fewshot_random_seed=args.seed,
    )
    if results is None:
        raise RuntimeError(f"lm_eval returned no results for {task}")
    return {key: results[key] for key in RESULT_KEYS if key in results}


def evaluate_with_fallback(model: HFLM, task: str, args: EvalArguments) -> dict[str, Any]:
    """Run a task, halving the batch size and retrying when the GPU runs out of memory."""
    while True:
        try:
            return evaluate_task(model, task, args)
        except torch.cuda.OutOfMemoryError:
            batch = int(model.batch_size_per_gpu)
            if batch <= 1:
                raise
            model.batch_size_per_gpu = batch // 2
            torch.cuda.empty_cache()
            print(f"[rl_accel] {task}: out of GPU memory, retrying with batch {batch // 2}")


def main(argv: Sequence[str] | None = None) -> None:
    """Evaluate one model task by task and write ``results.json`` and ``summary.json``.

    Every finished task is stored in ``<output_dir>/tasks``; a re-run with the same
    settings skips it, so an interrupted evaluation loses at most one task.
    """
    args = parse_args(argv)
    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    settings = _settings(args)
    output_dir = Path(args.output_dir)
    task_dir = output_dir / TASKS_DIR
    task_dir.mkdir(parents=True, exist_ok=True)
    batch_size: int | str = int(args.batch_size) if args.batch_size.isdigit() else args.batch_size

    model: HFLM | None = None
    merged: dict[str, dict[str, Any]] = {key: {} for key in RESULT_KEYS}
    for task in tasks:
        checkpoint = task_dir / f"{task}.json"
        stored = _load_checkpoint(checkpoint, settings)
        if stored is None:
            if model is None:
                model = HFLM(
                    pretrained=args.model_path,
                    dtype=resolve_dtype(args.dtype),
                    enable_thinking=args.enable_thinking,
                    batch_size=batch_size,
                    device="cuda" if torch.cuda.is_available() else "cpu",
                )
            start = time.perf_counter()
            stored = {"settings": settings, **evaluate_with_fallback(model, task, args)}
            stored["seconds"] = time.perf_counter() - start
            checkpoint.write_text(json.dumps(stored, indent=2, default=str), encoding="utf-8")
            print(f"[rl_accel] {task} done in {stored['seconds']:.0f}s -> {checkpoint}")
        else:
            print(f"[rl_accel] {task}: reusing {checkpoint}")
        for key in RESULT_KEYS:
            merged[key].update(stored.get(key, {}))

    (output_dir / RESULTS_FILE).write_text(
        json.dumps(merged, indent=2, default=str), encoding="utf-8"
    )
    summary = summarize(merged, tasks)
    (output_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
