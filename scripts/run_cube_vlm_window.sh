#!/usr/bin/env bash
# One 4-GPU experiment in an existing single-node Slurm allocation.
# Configure CUDA_VISIBLE_DEVICES, C (run directory), model and Python environment first.
set -euo pipefail
export TZ=Asia/Shanghai TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
: "${C:?Set C to the experiment folder}" "${END_EPOCH:?Set END_EPOCH to a Unix timestamp}"
model=${MODEL:-"$PWD/.cube-local/cv3/qwen"}
mode=${1:?Choose motion or logic}
case "$mode" in
  motion|logic) ;;
  *) exit 2 ;;
esac
dest="$C/window-$mode"
mkdir -p "$dest"
for name in train0 train1 train2 train3 val test; do
  test -e "$C/data/$name.done" || { echo "Missing $name"; exit 3; }
done
test -s "$C/cube-lora/adapter_model.safetensors"
echo "$(date -Is) Starting $mode on $CUDA_VISIBLE_DEVICES"
# Reserve the last four minutes for one held-out evaluation and shutdown.
stop=$((END_EPOCH-240))
for attempt in 1 2; do
  remaining=$((stop-$(date +%s)))
  ((remaining>60)) || break
  batch=16
  if ((attempt==2)); then batch=8; fi
  if timeout --kill-after=15s "$((remaining+35))s" python -m torch.distributed.run --standalone --nproc-per-node=4 \
      scripts/train_spatial_vlm.py "$mode" "$model" "$C/data" "$C/cube-lora" "$dest" \
      --deadline "$stop" --batch "$batch"; then break; fi
  echo "$(date -Is) Attempt $attempt exited early"
  sleep 5
done
test -s "$dest/best/adapter_model.safetensors"
remaining=$((END_EPOCH-$(date +%s)-10))
((remaining>10)) || exit 4
echo "$(date -Is) Evaluating $mode"
timeout --kill-after=5s "${remaining}s" python scripts/train_spatial_vlm.py "$mode" "$model" "$C/data" "$C/cube-lora" "$dest" --test
echo "$(date -Is) Completed $mode"
