#!/usr/bin/env bash
set -euo pipefail
cd /sgl-workspace/sglang/benchmark/wan22_i2v
export PYTHONPATH=/sgl-workspace/sglang/python:$PWD PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=0,1,2,3 PYTORCH_ALLOC_CONF=expandable_segments:True
exec 9>/exp/run.lock
flock -n 9 || exit 2
[[ "$1" =~ ^[a-zA-Z0-9_-]+$ && "$2" =~ ^[a-zA-Z0-9_-]+$ && -f /exp/.wan22-results ]]
input=/exp/stage1/$1
out=/exp/stage1/$2
[[ $(cat "$input/exit") == 0 && -f "$input/head603020.json" ]]
cmp "$input/head603020.json" stage1/head603020.json
for step in 0 1 2 3; do
    for rank in 0 1 2 3; do
        [[ -s "$input/step$step-rank$rank.pt" ]]
    done
done
mkdir "$out"
exec >"$out/log" 2>&1
trap 'echo $? >"$out/exit"' EXIT
shift 2
profiler=()
if [[ ${1:-} == profile ]]; then
    shift
    profiler=(nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --output="$out/trace")
fi
"${profiler[@]}" torchrun --nnodes=1 --master-addr=127.0.0.1 --master-port=29568 \
    --nproc-per-node=4 ulysses/replay.py "$input" "$@"
if [[ ${#profiler[@]} -gt 0 ]]; then
    nsys export --type sqlite --output="$out/trace.sqlite" "$out/trace.nsys-rep"
fi
