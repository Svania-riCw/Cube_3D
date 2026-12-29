#!/usr/bin/env bash
# Insert the model trace after rectification, keeping the original solve and later chapters.
set -euo pipefail
src=${1:?original 90 second MP4 required}
frames=${2:?frame directory required}
out=${3:?output directory required}
mkdir -p "$out"
ff=${FFMPEG:-ffmpeg}
for f in .cube-local/packages/imageio_ffmpeg/binaries/ffmpeg-linux-*; do if [[ -x $f ]]; then ff=$f; fi; done
# Crossfade an excerpt from the project's existing score. Keep all original foley in sync.
"$ff" -nostdin -hide_banner -v error -y -threads 3 -t 13 -i "$src" \
  -framerate 24 -threads 2 -i "$frames/%04d.jpg" -threads 3 -ss 13 -i "$src" \
  -ss 24 -t 13 -i journey/data/score.m4a -filter_complex_threads 4 -filter_complex \
  '[0:v]setpts=PTS-STARTPTS[v0];[1:v]scale=1920:1080:out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1,setpts=PTS-STARTPTS[v1];[2:v]setpts=PTS-STARTPTS[v2];[v0][v1][v2]concat=n=3:v=1:a=0,fps=24,split=2[hd][sm];[sm]scale=1280:720:flags=lanczos[web];[0:a]aresample=48000,atrim=duration=13,asetpts=PTS-STARTPTS[a0];[3:a]aresample=48000,volume=0.73,atrim=duration=13,asetpts=PTS-STARTPTS[a1];[2:a]aresample=48000,atrim=duration=77,asetpts=PTS-STARTPTS[a2];[a0][a1]acrossfade=d=0.5:c1=qsin:c2=qsin[a];[a][a2]acrossfade=d=0.5:c1=qsin:c2=qsin,asplit=2[am][aw]' \
  -map '[hd]' -map '[am]' -colorspace bt709 -color_trc bt709 -color_primaries bt709 -c:v libx264 -threads 5 -crf 17 -preset veryfast -c:a aac -b:a 224k -movflags +faststart -metadata title='方寸世界 · VLM 空间记忆' "$out/CUBE.mp4" \
  -map '[web]' -map '[aw]' -colorspace bt709 -color_trc bt709 -color_primaries bt709 -c:v libvpx-vp9 -row-mt 1 -threads 6 -tile-columns 2 -speed 5 -crf 29 -b:v 0 -c:a libopus -b:a 128k "$out/CUBE.webm"
for ext in mp4 webm; do
 "$ff" -nostdin -hide_banner -xerror -threads 3 -i "$out/CUBE.$ext" -f null - 2>"$out/$ext.log"
 grep -q 'frame= *2448 ' "$out/$ext.log"
done
echo 'verified both films'
