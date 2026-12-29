#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENCV_FOR_THREADS_NUM=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH="$PWD/.cube-local/cv3/lib:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
if [[ -z "${CUBE_PYTHON:-}" && -x "$HOME/miniconda3/envs/rltf_verl/bin/python" ]]; then
  export CUBE_PYTHON="$HOME/miniconda3/envs/rltf_verl/bin/python"
fi
exec ./run_cube.sh --vlm --no-browser --port 8876 "$@"
