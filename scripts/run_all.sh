#!/usr/bin/env bash
# Reproduce the whole study: base evaluation, GRPO, CPPO at several pruning rates,
# evaluation of every trained model and the report tables.
# PRUNING_RATES="0.5 0.75" by default; all settings of scripts/common.sh apply.
cd "$(dirname "$0")/.."
source scripts/common.sh

PRUNING_RATES="${PRUNING_RATES:-0.5 0.75}"

bash scripts/evaluate.sh base
bash scripts/train_grpo.sh
bash scripts/evaluate.sh grpo
for RATE in $PRUNING_RATES; do
  bash scripts/train_cppo.sh "$RATE"
  bash scripts/evaluate.sh "cppo_p${RATE}"
done
bash scripts/make_report.sh
