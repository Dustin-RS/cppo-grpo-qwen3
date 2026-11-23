#!/usr/bin/env bash
# GRPO + CPPO post-training. Usage: train_cppo.sh [PRUNING_RATE] [extra train args]
# Output: $RUNS_DIR/cppo_p<rate>
cd "$(dirname "$0")/.."
source scripts/common.sh

PRUNING_RATE="${1:-0.5}"
shift || true
OUTPUT_DIR="$RUNS_DIR/cppo_p${PRUNING_RATE}"
for ((i = 1; i <= $#; i++)); do
  if [[ "${!i}" == "--output_dir" ]]; then
    j=$((i + 1))
    OUTPUT_DIR="${!j}"
  fi
done
skip_finished "$OUTPUT_DIR"
# shellcheck disable=SC2046
python -m rl_accel.train --method cppo --pruning_rate "$PRUNING_RATE" \
  --output_dir "$RUNS_DIR/cppo_p${PRUNING_RATE}" $(train_args) "$@"
