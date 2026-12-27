#!/bin/bash
set -eu
ffmpeg_bin=${FFMPEG:-$(echo .cube-local/packages/imageio_ffmpeg/binaries/ffmpeg-*)}
"$ffmpeg_bin" -loglevel error -y -framerate 24 -i "${DIR:-/tmp/heritage-frames}/%04d.jpg" -vf 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p' -colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:v libx264 -threads 5 -crf 15 -preset medium -movflags +faststart demo/Cube_3D_Heritage.mp4
