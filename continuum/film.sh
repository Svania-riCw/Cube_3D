#!/usr/bin/env bash
set -eu
export W=1920 JOBS=${JOBS:-4} MODE=film OUT=${OUT:-/tmp/cubepass/frames}
mkdir -p "$OUT"
for ((i=0;i<JOBS;i++)); do
 RANK=$i node "${ENTRY:-continuum/render.mjs}" >"$OUT/worker-$i.log" 2>&1 &
 sleep 1
done
wait
test "$(find "$OUT" -name '*.jpg'|wc -l)" -eq 2160
