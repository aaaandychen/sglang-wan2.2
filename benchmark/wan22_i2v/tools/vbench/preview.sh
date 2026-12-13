#!/usr/bin/env bash
set -e
tools=$(cd "$(dirname "$0")/../.." && pwd -P)/.local/vbench
cd "${WAN_VBENCH_ROOT:-${WAN_DATA_ROOT:-$(cat "$tools/../data-root")}/experiments/wan22-vbench}/source"
ff=$(echo "$tools"/bin/imageio_ffmpeg/binaries/ffmpeg-linux*)
for f in candidates/*.url; do
 j=${f%.url}
 "$ff" -nostdin -hide_banner -i "$j.jpg" -vf scale=288:162 -frames:v 1 -y "$j.png" 2>&1 | grep 'Video: mjpeg' | cut -c 1-128
 echo "$j"
done
"$ff" -hide_banner -loglevel error -pattern_type glob -i 'candidates/*.png' -vf tile=4x4 -frames:v 1 -y preview.jpg
