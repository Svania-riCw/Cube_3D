#!/usr/bin/env bash
# Reuse the 90 s original picture and copy the already synchronized 102 s soundtrack.
set -euo pipefail
base=${1:?original 90s file}
dir=${2:?staging directory with frames/ and original/}
ext=${3:?mp4 or webm}
ff=${FFMPEG:-ffmpeg}
for f in .cube-local/packages/imageio_ffmpeg/binaries/ffmpeg-linux-*; do if [[ -x $f ]];then ff=$f;fi;done
test -s "$dir/frames/0287.jpg"
case "$ext" in
  mp4) codec=(-c:v libx264 -threads 6 -crf 17 -preset veryfast -movflags +faststart); size=1920:1080;;
  webm) codec=(-c:v libvpx-vp9 -row-mt 1 -threads 6 -tile-columns 2 -speed 5 -crf 29 -b:v 0); size=1280:720;;
  *) exit 1;;
esac
"$ff" -nostdin -v error -stats -y -threads 2 -t 13 -i "$base" -framerate 24 -threads 2 -i "$dir/frames/%04d.jpg" -threads 2 -ss 13 -i "$base" -i "$dir/original/CUBE.$ext" \
  -filter_complex_threads 2 -filter_complex "[0:v]setpts=PTS-STARTPTS[v0];[1:v]scale=1920:1080:out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1,setpts=PTS-STARTPTS[v1];[2:v]setpts=PTS-STARTPTS[v2];[v0][v1][v2]concat=n=3:v=1:a=0,fps=24,scale=$size:flags=lanczos[out]" \
  -map '[out]' -map 3:a:0 -c:a copy -colorspace bt709 -color_trc bt709 -color_primaries bt709 "${codec[@]}" -metadata title='方寸世界 · VLM 空间记忆与实拍复测' "$dir/CUBE.$ext"
"$ff" -nostdin -hide_banner -xerror -threads 3 -i "$dir/CUBE.$ext" -f null - 2>"$dir/$ext.decode"
grep -q 'frame= *2448 ' "$dir/$ext.decode"
echo "verified $ext"
