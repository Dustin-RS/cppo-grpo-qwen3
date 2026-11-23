"""Collect training and evaluation metrics of all runs into report tables.

``python -m rl_accel.report --runs_dir runs`` prints a Markdown table, and can also
refresh the results block of ``README.md`` and the LaTeX table used by the report.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rl_accel.cli import parse_dataclass

START_MARKER = "<!-- RESULTS:START -->"
END_MARKER = "<!-- RESULTS:END -->"
PRIMARY_METRICS = {
    "gsm8k": "exact_match,flexible-extract",
    "minerva_math": "math_verify,none",
    "aime24": "exact_match,none",
}
HEADER = [
    "Run",
    "P",
    "k/G",
    "Opt. steps",
    "Train time, s",
    "Speedup",
    "Generation, s",
    "Update, s",
    "Update speedup",
    "Peak mem rollout / update, MiB",
    "Final reward",
    "gsm8k",
    "minerva_math",
    "aime24",
]


COST_COLUMNS = tuple(range(10))
QUALITY_COLUMNS = (0, 1, 10, 11, 12, 13)


@dataclass
class ReportArguments:
    """Command line arguments of ``python -m rl_accel.report``."""

    runs_dir: str = field(default="runs", metadata={"help": "Directory with one folder per run."})
    baseline: str = field(default="grpo", metadata={"help": "Run that speedups are relative to."})
    readme: str | None = field(default=None, metadata={"help": "README to update in place."})
    latex: str | None = field(
        default=None,
        metadata={"help": "LaTeX cost table to write; '<name>_quality.tex' gets the scores."},
    )


def _load(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def _fmt(value: float | None, digits: int = 1, percent: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.{digits}f}" if percent else f"{value:.{digits}f}"


def _ratio(reference: float | None, value: float | None) -> str:
    if not reference or not value:
        return "n/a"
    return f"{reference / value:.2f}x"


def _scores(summary: dict[str, Any] | None) -> list[str]:
    scores = []
    for task, metric in PRIMARY_METRICS.items():
        value = (summary or {}).get(task, {}).get(metric)
        scores.append(_fmt(value, percent=True))
    return scores


def build_rows(runs_dir: Path, baseline: str) -> list[list[str]]:
    """Return one table row per run found in ``runs_dir`` (baseline run first)."""
    reference = _load(runs_dir / baseline / "train_metrics.json") or {}
    reference_time = reference.get("train_runtime_seconds")
    reference_update = reference.get("phases", {}).get("update_seconds")
    names = sorted(path.name for path in runs_dir.iterdir() if path.is_dir())
    names.sort(key=lambda name: name != baseline)
    rows = []
    for name in names:
        metrics = _load(runs_dir / name / "train_metrics.json")
        summary = _load(runs_dir / name / "eval" / "summary.json")
        if metrics is None and summary is None:
            continue
        if metrics is None:
            rows.append([name, "n/a", "n/a"] + ["n/a"] * 8 + _scores(summary))
            continue
        phases = metrics["phases"]
        plan = metrics["batch_plan"]
        group = metrics["arguments"]["num_generations"]
        rows.append(
            [
                name,
                _fmt(metrics["pruning_rate"], digits=3),
                f"{plan['kept_per_group']}/{group}",
                str(metrics["optimizer_steps"]),
                _fmt(metrics["train_runtime_seconds"]),
                _ratio(reference_time, metrics["train_runtime_seconds"]),
                _fmt(phases["generation_seconds"]),
                _fmt(phases["update_seconds"]),
                _ratio(reference_update, phases["update_seconds"]),
                f"{phases['rollout_peak_mib']:.0f} / {phases['update_peak_mib']:.0f}",
                _fmt(metrics["final_reward"], digits=3),
                *_scores(summary),
            ]
        )
    return rows


def to_markdown(rows: list[list[str]]) -> str:
    """Render the rows as a GitHub Markdown table."""
    lines = ["| " + " | ".join(HEADER) + " |", "|" + "---|" * len(HEADER)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def to_latex(rows: list[list[str]], columns: Sequence[int]) -> str:
    """Render the selected columns as a LaTeX ``tabular`` (requires ``booktabs``)."""

    def line(cells: list[str]) -> str:
        picked = [cells[index].replace("_", "\\_").replace("%", "\\%") for index in columns]
        return " & ".join(picked) + " \\\\"

    lines = ["\\begin{tabular}{l" + "r" * (len(columns) - 1) + "}", "\\toprule"]
    lines += [line(HEADER), "\\midrule"]
    lines += [line(row) for row in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def update_readme(readme: Path, table: str) -> None:
    """Replace the block between the results markers of ``readme`` with ``table``."""
    text = readme.read_text(encoding="utf-8")
    start = text.index(START_MARKER) + len(START_MARKER)
    end = text.index(END_MARKER)
    readme.write_text(f"{text[:start]}\n{table}\n{text[end:]}", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    """Build the comparison tables from the runs directory."""
    args = parse_dataclass(ReportArguments, argv)
    rows = build_rows(Path(args.runs_dir), args.baseline)
    table = to_markdown(rows)
    print(table)
    if args.readme:
        update_readme(Path(args.readme), table)
    if args.latex:
        cost_path = Path(args.latex)
        quality_path = cost_path.with_name(f"{cost_path.stem}_quality.tex")
        cost_path.write_text(to_latex(rows, COST_COLUMNS), encoding="utf-8")
        quality_path.write_text(to_latex(rows, QUALITY_COLUMNS), encoding="utf-8")


if __name__ == "__main__":
    main()
