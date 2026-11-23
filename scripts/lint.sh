#!/usr/bin/env bash
# Static checks and unit tests. All three must pass without findings.
set -euo pipefail
cd "$(dirname "$0")/.."

python -m pylint src/rl_accel tests
python -m mypy src/rl_accel tests
python -m pytest -q
