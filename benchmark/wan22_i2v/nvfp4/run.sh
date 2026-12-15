#!/usr/bin/env bash
# In the existing wan22-i2v container, using a fresh result ID each time.
set -euo pipefail
cd /sgl-workspace/sglang/benchmark/wan22_i2v
export CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/sgl-workspace/sglang/python:$PWD
mode=${1:?calibrate, convert, check, formal or profile}
id=${2:?unique result id}
[[ $id =~ ^[a-zA-Z0-9_-]+$ && -f /exp/.wan22-results ]]
exec 9>/exp/run.lock
flock -n 9 || exit 2
base=/exp/stage1
out="$base/$id"
mkdir "$out"
exec >"$out/log" 2>&1
trap 'echo $? >"$out/exit"' EXIT
weights=${WAN_NVFP4_ROOT:-/exp/nvfp4/260412}
script=stage1/serve_bench.py
components=(--dit-cpu-offload false --dit-layerwise-offload false --layerwise-offload-components text_encoder)
profiler=()
case "$mode" in
  calibrate)
    export WAN_OBSERVE="$out"
    script=nvfp4/calibrate.py
    weights=/exp/weights
    components=(--dit-layerwise-offload true --layerwise-offload-components dit text_encoder --component-quantizations.transformer fp8 --component-quantizations.transformer_2 fp8)
    opts=(--ids i2v-07,i2v-01,i2v-03 --repeat 1) ;;
  convert)
    python -u nvfp4/quantize.py "$base/${3:?calibration run}" "$weights"
    exit 0 ;;
  check)
    opts=(--ids i2v-07,i2v-09 --repeat 1 --step-trace --save-latents)
    script=nvfp4/check.py
    export WAN_OBSERVE="$out" ;;
  formal)
    opts=(--ids all --repeat 2 --step-trace --reference-pass) ;;
  profile)
    opts=(--ids i2v-07 --repeat 1 --enable-layerwise-nvtx-marker true)
    profiler=(nsys profile --sample=none --cpuctxsw=none --cuda-flush-interval=1000 --trace=cuda,nvtx --output="$out/trace") ;;
  *) exit 2 ;;
esac
"${profiler[@]}" python -u "$script" --run-dir "$out" "${opts[@]}" \
    --model-path /models/Wan2.2-I2V-A14B-Diffusers --num-gpus 4 \
    --text-encoder-cpu-offload --pin-cpu-memory "${components[@]}" --vae-tiling true \
    --flow-shift 5 --boundary-ratio 0.9 --scheduler-class-override WanStepDistillScheduler \
    --ulysses-degree 4 --enable-cfg-parallel false --num-inference-steps 4 \
    --guidance-scale 1 --guidance-scale-2 1 --disable-conditioning-cache \
    --component-attention-backends.transformer.self sparge_sm120 \
    --component-attention-backends.transformer.cross torch_sdpa \
    --attention-backend-config stage1/head603020.json \
    --component-weights-paths.transformer "$weights/transformer" \
    --component-weights-paths.transformer_2 "$weights/transformer_2"
if [[ $mode == profile ]]; then
    nsys export --type sqlite --output="$out/trace.sqlite" "$out/trace.nsys-rep"
fi
