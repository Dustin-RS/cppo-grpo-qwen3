#!/usr/bin/env bash
# Shared settings of all experiment scripts. Every value can be overridden from the
# environment, e.g. `NUM_TRAIN_QUESTIONS=2048 bash scripts/run_all.sh`.
set -euo pipefail

export MODEL="${MODEL:-Qwen/Qwen3-0.6B}"
export RUNS_DIR="${RUNS_DIR:-runs}"
export NUM_TRAIN_QUESTIONS="${NUM_TRAIN_QUESTIONS:-512}"
export NUM_GENERATIONS="${NUM_GENERATIONS:-8}"
export UPDATE_BATCH_SIZE="${UPDATE_BATCH_SIZE:-4}"
export GRAD_ACCUM="${GRAD_ACCUM:-8}"
export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-16}"
export MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-512}"
export SEED="${SEED:-42}"
# Extra flags appended to every training command, e.g. "--use_vllm" or "--use_lora".
export EXTRA_TRAIN_ARGS="${EXTRA_TRAIN_ARGS:-}"
# Evaluation: EVAL_LIMIT caps the documents per task (empty = full benchmarks).
export EVAL_TASKS="${EVAL_TASKS:-gsm8k,minerva_math,aime24}"
export EVAL_LIMIT="${EVAL_LIMIT:-}"
export EVAL_MAX_GEN_TOKS="${EVAL_MAX_GEN_TOKS:-512}"
# FORCE=1 retrains a run whose train_metrics.json already exists.
export FORCE="${FORCE:-0}"
export EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"

skip_finished() {
  if [[ "$FORCE" != "1" && -f "$1/train_metrics.json" && -d "$1/final" ]]; then
    echo "[rl_accel] $1 is already trained, skipping (FORCE=1 to retrain)"
    exit 0
  fi
}

train_args() {
  echo --model_name "$MODEL" \
    --num_train_questions "$NUM_TRAIN_QUESTIONS" \
    --num_generations "$NUM_GENERATIONS" \
    --update_batch_size "$UPDATE_BATCH_SIZE" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --rollout_batch_size "$ROLLOUT_BATCH_SIZE" \
    --max_completion_length "$MAX_COMPLETION_LENGTH" \
    --seed "$SEED" $EXTRA_TRAIN_ARGS
}
