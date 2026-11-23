#!/usr/bin/env bash
# Evaluate one model with lm_eval on gsm8k, minerva_math and aime24.
# Usage: evaluate.sh RUN_NAME [MODEL_PATH]
#   evaluate.sh base            -> the untouched $MODEL, results in $RUNS_DIR/base/eval
#   evaluate.sh grpo            -> $RUNS_DIR/grpo/final, results in $RUNS_DIR/grpo/eval
cd "$(dirname "$0")/.."
source scripts/common.sh

RUN_NAME="${1:?usage: evaluate.sh RUN_NAME [MODEL_PATH]}"
if [[ "$RUN_NAME" == "base" ]]; then
  MODEL_PATH="${2:-$MODEL}"
else
  MODEL_PATH="${2:-$RUNS_DIR/$RUN_NAME/final}"
fi

LIMIT_ARGS=()
if [[ -n "$EVAL_LIMIT" ]]; then
  LIMIT_ARGS=(--limit "$EVAL_LIMIT")
fi
python -m rl_accel.evaluate --model_path "$MODEL_PATH" \
  --output_dir "$RUNS_DIR/$RUN_NAME/eval" --tasks "$EVAL_TASKS" \
  --batch_size "$EVAL_BATCH_SIZE" --max_gen_toks "$EVAL_MAX_GEN_TOKS" "${LIMIT_ARGS[@]}"
