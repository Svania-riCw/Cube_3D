#!/usr/bin/env bash
set -eu
export W=1920 JOBS=${JOBS:-4} MODE=film OUT=${OUT:-/tmp/fc/frames}
mkdir -p "$OUT"
for ((i=0;i<JOBS;i++)); do
 RANK=$i node "${ENTRY:-journey/render.mjs}" >"$OUT/worker-$i.log" 2>&1 &
 sleep 1
done
wait
test "$(find "$OUT" -name '*.jpg'|wc -l)" -eq 2160
