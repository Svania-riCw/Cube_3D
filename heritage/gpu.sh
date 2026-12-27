#!/bin/bash
set -eu
export PYTHONPATH=$PWD/.cube-local/heritage/gpu:$PWD/.cube-local/heritage/pkg:$PYTHONPATH
out=$HOME/cube_relief_runs/heritage/$1
mkdir -p "$out"
src=$PWD/.cube-local/heritage/raw/$1.zip
if [[ "$1" == courtyard ]]; then src=$PWD/.cube-local/heritage/raw/courtyard;fi
shift
python -u heritage/stereo.py "$src" "$out" "$@" > "$out/colmap.log" 2>&1 || { tail -20 "$out/colmap.log"; exit 1; }
grep '^MVS' "$out/colmap.log"
