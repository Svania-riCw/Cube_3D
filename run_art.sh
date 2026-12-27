#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
if [ -z "${CUBE_PYTHON:-}" ]; then
  if [ -x "$PWD/env/bin/python" ]; then
    CUBE_PYTHON="$PWD/env/bin/python"
  elif [ -x "$HOME/SDPO/envs/sdpo_a100/bin/python" ]; then
    CUBE_PYTHON="$HOME/SDPO/envs/sdpo_a100/bin/python"
  fi
fi
export PYTHONPATH="$PWD/.cube-local/packages:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="$PWD/.cube-local/torch"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}" OPENBLAS_NUM_THREADS=1
exec "${CUBE_PYTHON:-python3}" -u run_web.py --no-camera --no-browser --preload-art "$@"
