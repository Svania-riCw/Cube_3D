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
for i in {0..2159};do
 printf -v frame '%04d' "$i"
 test -s "$work/frames/$frame.jpg" || { echo missing "$i";exit 1; }
done
# Encode both releases directly from the same frames and original mix.
"$ff" -hide_banner -v error -stats -nostdin -y -threads 3 -framerate 24 -i "$work/frames/%04d.jpg" -i "$work/audio.wav" \
 -filter_complex_threads 4 -filter_complex '[0:v]split=2[full][small];[full]scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[hd];[small]scale=1280:720:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p[web]' \
 -map '[hd]' -map 1:a -colorspace bt709 -color_trc bt709 -color_primaries bt709 -c:v libx264 -threads 6 -crf 18 -preset fast -c:a aac -b:a 224k -movflags +faststart -metadata title='方寸世界 · Worlds Within' "$work/CUBE.mp4" \
 -map '[web]' -map 1:a -colorspace bt709 -color_trc bt709 -color_primaries bt709 -c:v libvpx-vp9 -row-mt 1 -threads 6 -tile-columns 2 -speed 4 -crf 29 -b:v 0 -c:a libopus -b:a 128k "$work/CUBE.webm"
for ext in mp4 webm;do
 "$ff" -v error -xerror -threads 3 -i "$work/CUBE.$ext" -f null -
 cp "$work/CUBE.$ext" "demo/CUBE.next.$ext"
done
# Four full frames from the final edit for the course-demo guide.
"$ff" -v error -nostdin -y -threads 3 -i "$work/CUBE.mp4" -vf "select='eq(n,818)+eq(n,1055)+eq(n,1765)+eq(n,1977)',scale=960:540:flags=lanczos,tile=2x2" -frames:v 1 -q:v 2 demo/CUBE_CV.next.jpg
mv demo/CUBE_CV.next.jpg demo/CUBE_CV.jpg
cp "$work/frames/2112.jpg" demo/CUBE.next.jpg
for ext in mp4 webm jpg;do mv "demo/CUBE.next.$ext" "demo/CUBE.$ext";done
