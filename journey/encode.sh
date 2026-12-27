#!/usr/bin/env bash
set -eu
src=${OUT:-/tmp/fc/frames}
ff=${FFMPEG:-ffmpeg}
test "$(find "$src" -name '*.jpg'|wc -l)" -eq 2160
"$ff" -v warning -stats -threads 4 -framerate 24 -i "$src/%04d.jpg" -i journey/data/score.m4a -vf 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p' -colorspace bt709 -color_trc bt709 -color_primaries bt709 -threads 6 -c:v libx264 -crf 15 -preset medium -c:a copy -movflags +faststart -y demo/World_in_a_Cube.mp4
"$ff" -xerror -nostats -threads 3 -i demo/World_in_a_Cube.mp4 -af volumedetect -f null -
cp "$src/2090.jpg" demo/World_in_a_Cube.jpg
