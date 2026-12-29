#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="src:.cube-local/journey:.cube-local/packages:.cube-local/cv3/lib${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "${PYTHON:-python}" -u scripts/live_capture.py "$@"
