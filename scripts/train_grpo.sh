#!/usr/bin/env bash
# Baseline: GRPO post-training with TRL. Output: $RUNS_DIR/grpo
cd "$(dirname "$0")/.."
source scripts/common.sh

skip_finished "$RUNS_DIR/grpo"
# shellcheck disable=SC2046
python -m rl_accel.train --method grpo --output_dir "$RUNS_DIR/grpo" $(train_args) "$@"
