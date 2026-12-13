#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$here/../.." && pwd -P)
a=${WAN_DATA_ROOT:-$(cat "$here/.local/data-root")}
results="$here/.local/results"
weights="$a/experiments/wan22-stage02/weights"
cases="$a/experiments/wan22-vbench/wan22-i2v-10-v2"
model=Wan2.2-I2V-A14B-Diffusers
image=sha256:e21b633654406e021e6c9af832ccd5a6b2b07ea083f2b1b1e11c3a59ccbf1b4d
code=/sgl-workspace/sglang/benchmark/wan22_i2v
mode=${1:-start}
case "$mode" in
  start|--check) access=ro ;;
  --repack) access=rw; mkdir -p "$weights" ;;
  *) echo "Usage: bash setup.sh [--check|--repack]" >&2; exit 2 ;;
esac
for path in "$a/$model" "$a/Wan2.2-Distill-Models" "$cases" "$weights"; do
  [[ -d "$path" ]] || { echo "Missing $path" >&2; exit 1; }
done
mkdir -p "$results/weights"
touch "$results/.wan22-results"
args=(--network none --shm-size=64g -w /exp
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e OMP_NUM_THREADS=4
  -e PYTHONDONTWRITEBYTECODE=1
  -v "$repo:/sgl-workspace/sglang:ro" -v "$a/$model:/models/$model:ro"
  -v "$a/Wan2.2-Distill-Models:/distill:ro" -v "$cases:/cases:ro"
  -v "$results:/exp:rw" -v "$weights:/exp/weights:$access")
case "$mode" in
  --check)
    docker run --rm "${args[@]}" -e CUDA_VISIBLE_DEVICES= "$image" bash -ec '
      test -f /exp/.wan22-results && test -w /exp || exit 1
      test -r /cases/cases.jsonl
      test -r /models/Wan2.2-I2V-A14B-Diffusers/model_index.json
      for comp in transformer transformer_2; do test -r "/exp/weights/$comp/config.json"; done
      python -m pytest -q -p no:cacheprovider "$1/test_scheduler.py"
    ' bash "$code" ;;
  --repack)
    docker run --rm "${args[@]}" -e CUDA_VISIBLE_DEVICES= "$image" python "$code/repack.py" ;;
  start)
    gpus=$(nvidia-smi -i 0,1,2,3 --query-gpu=uuid --format=csv,noheader | paste -sd, -)
    docker run -d --name wan22-i2v --gpus "\"device=$gpus\"" "${args[@]}" \
      -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e CUDA_VISIBLE_DEVICES=0,1,2,3 "$image" sleep infinity ;;
esac
