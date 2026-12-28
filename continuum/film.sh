#!/usr/bin/env bash
set -euo pipefail
export MIRROR_WORK=${MIRROR_WORK:-${OUT:-/tmp/cubepass/worlds}}
bash continuum/mirror/finish.sh sound
bash continuum/mirror/render.sh 0 90 "${JOBS:-2}"
