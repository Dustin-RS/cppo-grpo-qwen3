#!/usr/bin/env bash
# Install the package with evaluation and development extras.
# Pass "vllm" as the first argument to also install the vLLM rollout backend.
set -euo pipefail
cd "$(dirname "$0")/.."

EXTRAS="eval,dev"
if [[ "${1:-}" == "vllm" ]]; then
  EXTRAS="eval,dev,vllm"
fi
python -m pip install -e ".[${EXTRAS}]"
