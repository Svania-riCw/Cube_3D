#!/usr/bin/env bash
set -euo pipefail
export MIRROR_WORK=${MIRROR_WORK:-${OUT:-/tmp/cubepass/worlds}}
bash continuum/mirror/finish.sh
node continuum/mirror/vlm_render.mjs "$MIRROR_WORK/vlm-frames"
bash continuum/mirror/vlm_finish.sh "$MIRROR_WORK/CUBE.mp4" "$MIRROR_WORK/vlm-frames" "$MIRROR_WORK/extended"
for ext in mp4 webm; do
 cp "$MIRROR_WORK/extended/CUBE.$ext" "demo/CUBE.next.$ext"
 mv "demo/CUBE.next.$ext" "demo/CUBE.$ext"
done
bash continuum/mirror/vlm_publish.sh
