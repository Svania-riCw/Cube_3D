#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
if [ -z "${CUBE_PYTHON:-}" ] && [ -x "$HOME/SDPO/envs/sdpo_a100/bin/python" ]; then
  CUBE_PYTHON="$HOME/SDPO/envs/sdpo_a100/bin/python"
fi
export PYTHONPATH="$PWD/.cube-local/journey:$PWD/.cube-local/packages:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}" OPENBLAS_NUM_THREADS=1
export YOLO_AUTOINSTALL=False
exec "${CUBE_PYTHON:-python3}" -u run_web.py --cube "$@"
