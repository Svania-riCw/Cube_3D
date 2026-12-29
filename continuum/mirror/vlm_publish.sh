#!/usr/bin/env bash
set -euo pipefail
dest=${1:-demo}
ff=${FFMPEG:-ffmpeg}
for f in .cube-local/packages/imageio_ffmpeg/binaries/ffmpeg-linux-*; do if [[ -x $f ]];then ff=$f;fi; done
"$ff" -nostdin -v error -y -threads 3 -ss 13 -i "$dest"/CUBE.mp4 -t 12 -filter:a 'afade=t=in:d=0.15,afade=t=out:st=11.5:d=0.5' -c:v libx264 -threads 4 -crf 17 -preset fast -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart "$dest"/CUBE_VLM.next.mp4
"$ff" -v error -xerror -threads 2 -i "$dest"/CUBE_VLM.next.mp4 -f null -
mv "$dest"/CUBE_VLM.next.mp4 "$dest"/CUBE_VLM.mp4
"$ff" -v error -y -threads 3 -i "$dest"/CUBE.mp4 -vf "select='eq(n,409)+eq(n,1343)+eq(n,2053)+eq(n,2265)',scale=960:540:flags=lanczos,tile=2x2" -frames:v 1 -q:v 2 "$dest"/CUBE_CV.next.jpg
mv "$dest"/CUBE_CV.next.jpg "$dest"/CUBE_CV.jpg
