#!/usr/bin/env bash
set -euo pipefail
umask 077
src=${1:?group 17 recording}
dir=${2:?private frame directory}
mkdir -p "$dir"
ff=${FFMPEG:-ffmpeg}
for f in .cube-local/packages/imageio_ffmpeg/binaries/ffmpeg-linux-*; do if [[ -x $f ]];then ff=$f;fi;done
# Preserve real speed. Pan slightly with the hand and soften the background to the right.
"$ff" -nostdin -y -v error -threads 2 -ss 0.875 -i "$src" -filter_complex_threads 2 \
 -vf "fps=24,crop=448:448:'266-2*clip((t-1.8)/1.1,0,1)':105,split=2[a][b];[b]boxblur=18:2[blur];[a][blur]blend=all_expr='A+(B-A)*clip((X/W-0.81)/0.065,0,1)',eq=gamma=1.18:contrast=1.05" \
 -frames:v 123 -start_number 0 -threads 2 -q:v 2 "$dir/%04d.jpg"
