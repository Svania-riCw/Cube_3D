#!/usr/bin/env bash
set -euo pipefail
d=${MIRROR_WORK:?}
ext=$1
ff=${FFMPEG:-.cube-local/packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2}
case $ext in
 mp4) audio=(-c:a aac -b:a 224k); scale=1920:1080; codec=(-c:v libx264 -crf 16 -preset veryfast -movflags +faststart);;
 webm) audio=(-c:a libopus -b:a 160k); scale=1280:720; codec=(-c:v libvpx-vp9 -row-mt 1 -tile-columns 2 -speed 5 -crf 28 -b:v 0);;
 *) exit 2;;
esac
"$ff" -nostdin -hide_banner -v error -stats -y -framerate 24 -threads 3 -i "$d/frames/%04d.jpg" -i "$d/mix.wav" -map 0:v:0 -map 1:a:0 "${audio[@]}" -af "volume=2.5dB,alimiter=limit=0.83:attack=5:release=75:level=false:latency=true" -metadata:s:a:0 language=eng -filter_threads 3 -vf "ass=$d/captions.ass,scale=$scale:out_color_matrix=bt709:out_range=tv:flags=lanczos,format=yuv420p,setsar=1" -colorspace bt709 -color_primaries bt709 -color_trc bt709 "${codec[@]}" -g 48 -threads 8 -metadata title="CUBE · Worlds Within" "$d/CUBE.$ext"
"$ff" -nostdin -xerror -hide_banner -threads 4 -i "$d/CUBE.$ext" -f null - 2>"$d/$ext.decode"
grep -qE 'frame= *2448 ' "$d/$ext.decode"
if [[ "$ext" == mp4 ]];then
 clip(){
  local name=$1 start=$2 length=$3
  "$ff" -nostdin -v error -y -threads 3 -ss "$start" -i "$d/CUBE.mp4" -t "$length" -filter:a "afade=t=in:d=0.15,afade=t=out:st=$((length-1)).5:d=0.5" -c:v libx264 -threads 6 -crf 16 -preset veryfast -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart "$d/CUBE_$name.mp4"
  "$ff" -v error -xerror -threads 3 -i "$d/CUBE_$name.mp4" -f null -
 }
 clip YOLO 6 7
 clip VLM 13 12
 clip Selimiye 52 19
 "$ff" -v error -y -threads 2 -i "$d/CUBE.mp4" -vf "select='eq(n,196)+eq(n,458)+eq(n,1418)+eq(n,1591)',scale=960:540:flags=lanczos,tile=2x2" -frames:v 1 -q:v 2 "$d/CUBE_CV.jpg"
 "$ff" -v error -y -threads 2 -ss 19.1 -i "$d/CUBE.mp4" -frames:v 1 -q:v 2 "$d/CUBE_VLM.jpg"
 cp "$d/frames/0121.jpg" "$d/CUBE.jpg"
fi
echo "PASS $ext"
