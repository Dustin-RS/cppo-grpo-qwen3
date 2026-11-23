"""Training data: DAPO-Math-17k questions rendered as chat prompts."""

from __future__ import annotations

from typing import Any

from datasets import Dataset, load_dataset

from rl_accel.config import SYSTEM_PROMPT

_LOCAL_SUFFIXES = (".json", ".jsonl")


def build_prompt(question: str) -> list[dict[str, str]]:
    """Wrap a problem statement into the chat prompt used for rollouts."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def _to_example(row: dict[str, Any]) -> dict[str, Any]:
    return {"prompt": build_prompt(str(row["prompt"])), "solution": str(row["solution"])}


def load_train_dataset(name: str, config: str, num_questions: int, seed: int) -> Dataset:
    """Load the training questions as ``prompt`` (chat messages) and ``solution`` columns.

    ``name`` is a Hub dataset id (``open-r1/DAPO-Math-17k-Processed``) or a local JSON /
    JSON-lines file with string ``prompt`` and ``solution`` fields. At most
    ``num_questions`` shuffled questions are kept.
    """
    if name.endswith(_LOCAL_SUFFIXES):
        dataset = load_dataset("json", data_files=name, split="train")
    else:
        dataset = load_dataset(name, config, split="train")
    dataset = dataset.shuffle(seed=seed)
    dataset = dataset.select(range(min(num_questions, len(dataset))))
    return dataset.map(_to_example, remove_columns=dataset.column_names)
