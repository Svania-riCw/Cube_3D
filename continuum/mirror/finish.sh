#!/usr/bin/env bash
set -euo pipefail
work=${MIRROR_WORK:-/tmp/cubepass/worlds}
ff=${FFMPEG:-ffmpeg}
if [[ -x .cube-local/packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2 ]];then ff=.cube-local/packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2;fi
if [[ "${1:-}" == sound ]];then
 OPENBLAS_NUM_THREADS=1 python continuum/mirror/foley.py
 "$ff" -loglevel error -y -i journey/data/score.m4a -i "$work/foley.wav" -filter_complex '[0:a]volume=0.76[score];[score][1:a]amix=inputs=2:normalize=0:duration=shortest,alimiter=limit=0.86:level=0:latency=1,afade=t=out:st=88.75:d=1.25' -ar 48000 -c:a pcm_s16le "$work/audio.wav"
 "$ff" -nostdin -hide_banner -i "$work/audio.wav" -af volumedetect -f null - 2>&1|tail -8
 exit
fi
for i in {0..2159};do test -s "$work/frames/$(printf '%04d' "$i").jpg" || { echo missing "$i";exit 1;};done
"$ff" -hide_banner -v error -stats -nostdin -y -threads 3 -framerate 24 -i "$work/frames/%04d.jpg" -i "$work/audio.wav" -vf 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p' -colorspace bt709 -color_trc bt709 -color_primaries bt709 -c:v libx264 -threads 6 -crf 18 -preset fast -c:a aac -b:a 224k -movflags +faststart -metadata title='方寸世界 · Worlds Within' "$work/CUBE.mp4"
"$ff" -v error -xerror -threads 3 -i "$work/CUBE.mp4" -f null -
cp "$work/CUBE.mp4" demo/CUBE.next.mp4 && mv demo/CUBE.next.mp4 demo/CUBE.mp4
cp "$work/frames/2112.jpg" demo/CUBE.next.jpg && mv demo/CUBE.next.jpg demo/CUBE.jpg
"$ff" -loglevel error -stats -nostdin -y -threads 3 -i demo/CUBE.mp4 -vf 'scale=1280:720:flags=lanczos' -c:v libvpx-vp9 -row-mt 1 -threads 6 -tile-columns 2 -speed 4 -crf 29 -b:v 0 -c:a libopus -b:a 128k "$work/CUBE.webm"
"$ff" -v error -xerror -threads 3 -i "$work/CUBE.webm" -f null -
cp "$work/CUBE.webm" demo/CUBE.next.webm && mv demo/CUBE.next.webm demo/CUBE.webm
