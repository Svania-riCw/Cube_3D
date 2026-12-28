#!/usr/bin/env bash
set -euo pipefail
export MIRROR_WORK=${MIRROR_WORK:-${OUT:-/tmp/cubepass/worlds}}
exec bash continuum/mirror/finish.sh
