#!/usr/bin/env bash
set -eu
export START=${1:-0} END=${2:-90} JOBS=${3:-6} MIRROR_WORK=${MIRROR_WORK:-/tmp/cubepass/mirror}
mkdir -p "$MIRROR_WORK"
pids=()
for ((i=0;i<JOBS;i++));do
 RANK=$i node "${ENTRY:-continuum/mirror/render.mjs}" >"$MIRROR_WORK/log-$START-$i" 2>&1 &
 pids+=($!)
 sleep 0.5
done
for pid in "${pids[@]}";do wait "$pid";done
