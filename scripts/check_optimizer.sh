#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if (( $# > 1 )) || [[ ${1:-} != "" && ${1:-} != --torch ]]; then
    echo 'Usage: scripts/check_optimizer.sh [--torch]' >&2
    exit 2
fi
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
export PYTHONOPTIMIZE=0
PYTHON="${PYTHON:-python3}"
lake --wfail build resume
lake env lean -DwarningAsError=true tests/OptimizerAudit.lean
lake env leanchecker Reshard.Optimizer Resume
"$PYTHON" -W error tests/test_optimizer.py
if [[ ${1:-} == --torch ]]; then
    "$PYTHON" scripts/optimizer_capture.py
    "$PYTHON" tests/optimizer_integration.py
fi
