#!/usr/bin/env bash
# One-minute CPU check of both training pipelines with a tiny random model.
# No downloads and no GPU are needed; the numbers it prints are meaningless.
set -euo pipefail
cd "$(dirname "$0")/.."

WORK_DIR="${1:-/tmp/rl_accel_smoke}"
rm -rf "$WORK_DIR"
python tests/tiny_assets.py "$WORK_DIR/assets"
COMMON=(--model_name "$WORK_DIR/assets/model" --dataset_name "$WORK_DIR/assets/train.jsonl"
  --num_train_questions 16 --num_generations 4 --update_batch_size 2
  --gradient_accumulation_steps 4 --rollout_batch_size 8 --max_completion_length 16)
python -m rl_accel.train --method grpo --output_dir "$WORK_DIR/runs/grpo" "${COMMON[@]}"
python -m rl_accel.train --method cppo --pruning_rate 0.5 \
  --output_dir "$WORK_DIR/runs/cppo_p0.5" "${COMMON[@]}"
python -m rl_accel.report --runs_dir "$WORK_DIR/runs"
