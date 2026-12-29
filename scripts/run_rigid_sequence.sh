#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/src:$PWD/.cube-local/cv3/lib:$PWD/.cube-local/packages
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m torch.distributed.run --standalone --nproc-per-node=8 scripts/train_rigid_sequence.py \
  .cube-local/cv3/qwen models/cube_vlm/motion "$1/data" "$1/$2" --steps "${3:-1200}"
