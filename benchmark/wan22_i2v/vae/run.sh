#!/usr/bin/env bash
set -euo pipefail
cd /sgl-workspace/sglang/benchmark/wan22_i2v
export PYTHONPATH=/sgl-workspace/sglang/python:$PWD PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=0,1,2,3 PYTORCH_ALLOC_CONF=expandable_segments:True
if [[ $1 == rgb24 ]]; then
    export TORCH_HOME=/exp/stage1/metrics
    export PYTHONPATH=$TORCH_HOME/packages:$PYTHONPATH
fi
exec 9>/exp/run.lock
flock -n 9 || exit 2
[[ "$2" =~ ^[a-zA-Z0-9_-]+$ && -f /exp/.wan22-results ]]
out=/exp/stage1/$2
mkdir "$out"
exec >"$out/log" 2>&1
trap 'echo $? >"$out/exit"' EXIT
torchrun --nnodes=1 --master-addr=127.0.0.1 --master-port=29568 --nproc-per-node=4 vae/encode_probe.py "$1"
