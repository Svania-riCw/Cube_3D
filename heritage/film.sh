#!/bin/bash
set -eu
export MODE=film WIDTH=1920 JOBS=${JOBS:-4} DIR=${DIR:-/tmp/heritage-frames}
mkdir -p "$DIR"
export CUBE_CHROME=${CUBE_CHROME:-$PWD/.cube-local/browser/chromium}
for ((r=0;r<JOBS;r++));do
  RANK=$r node "${SCRIPTS:-heritage}/render.mjs" >"$DIR/rank-$r.log" 2>&1 &
  sleep 1
done
wait
test "$(find "$DIR" -name '*.jpg' | wc -l)" -eq 1128
bash heritage/encode.sh
