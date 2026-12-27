#!/usr/bin/env bash
set -eu
ff=${FFMPEG:-$(echo .cube-local/packages/imageio_ffmpeg/binaries/ffmpeg-*)}
CLIP=$1 node "${ENTRY:-journey/cv/run.mjs}" >/tmp/fc/movie"$1".log 2>&1
"$ff" -loglevel error -threads 3 -framerate 24 -i /tmp/fc/clip"$1"/%03d.jpg -c:v libx264 -crf 16 -pix_fmt yuv420p -threads 4 -preset fast -movflags +faststart -y /tmp/fc/cv/"$1".mp4
