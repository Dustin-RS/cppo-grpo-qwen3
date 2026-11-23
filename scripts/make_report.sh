#!/usr/bin/env bash
# Rebuild the results tables in README.md and report/*.tex from $RUNS_DIR, and the PDF
# report when latexmk is installed.
cd "$(dirname "$0")/.."
source scripts/common.sh

python -m rl_accel.report --runs_dir "$RUNS_DIR" --readme README.md \
  --latex report/results_table.tex
if command -v latexmk >/dev/null 2>&1; then
  (cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex >/dev/null)
  echo "Report written to report/report.pdf"
fi
