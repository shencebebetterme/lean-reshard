#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if (( $# > 1 )) || [[ ${1:-} != "" && ${1:-} != --torch ]]; then
    echo 'Usage: scripts/check.sh [--torch]' >&2
    exit 2
fi
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONOPTIMIZE=0
PYTHON="${PYTHON:-python3}"
lake --wfail build
lake env lean -DwarningAsError=true tests/Examples.lean
lake env lean -DwarningAsError=true tests/Audit.lean
lake env leanchecker Reshard Main
"$PYTHON" -W error tests/test_cli.py
"$PYTHON" -W error tests/test_oracle.py
if [[ ${1:-} == --torch ]]; then
    "$PYTHON" scripts/capture.py
    "$PYTHON" tests/torch_diff.py
fi
