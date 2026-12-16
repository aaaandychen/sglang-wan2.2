#!/usr/bin/env bash
# In the existing wan22-i2v container, using a fresh result ID each time.
set -euo pipefail
cd /sgl-workspace/sglang/benchmark/wan22_i2v
export CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/sgl-workspace/sglang/python:$PWD
mode=${1:?calibrate, convert, check, formal, profile, prefix, late, prefix-profile, late-profile, mixed or capture-usp}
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
  capture-usp)
    export WAN_USP_CAPTURE="$out"
    cp stage1/head603020.json "$out/"
    script=ulysses/capture.py
    opts=(--ids i2v-07 --repeat 1) ;;
  mixed)
    # Change just one DiT's Linear weights. Keep the same sparse attention
    # budget, decoder precision and Ulysses topology as nvformal01.
    case ${3:?high-fp8 or low-fp8} in
      high-fp8) fp8=transformer ;;
      low-fp8)  fp8=transformer_2 ;;
      *) exit 2 ;;
    esac
    components+=("--component-quantizations.$fp8" fp8)
    if [[ ${WAN_MIXED_OFFLOAD_FP8:-0} == 1 ]]; then
        components+=(--component-residency "$fp8=component-offload")
        export WAN_CHECK_OFFLOAD_FP8=1
    fi
    # Accuracy probe only. Audit the active expert on each rank, never mix
    # the instrumented wall time with formal latency measurements.
    opts=(--ids "${4:-i2v-05,i2v-10,i2v-07}" --repeat 1 --reference-pass)
    if [[ ${WAN_MIXED_PLAIN:-0} == 1 ]]; then
        [[ ${WAN_MIXED_SIGNALS:-0} == 0 && ${WAN_MIXED_DELAY_HIGH:-0} == 0 ]] || exit 2
    else
        export WAN_OBSERVE="$out" WAN_CHECK_FP8="$fp8"
        script=nvfp4/check.py
        opts+=(--step-trace)
        if [[ ${WAN_MIXED_SIGNALS:-0} == 1 ]]; then
            opts+=(--save-latents)
        fi
    fi ;;
  formal|prefix|late|profile|prefix-profile|late-profile)
    case "$mode" in
      prefix*|late*) components+=(--wan-i2v-reuse-prefix) ;;
    esac
    if [[ $mode == late* ]]; then
        components+=(--wan-i2v-fp16-late-convs)
        if [[ -n ${WAN_DECODE_DEPTH:-} ]]; then
            [[ $WAN_DECODE_DEPTH =~ ^[234]$ ]] || exit 2
            components+=("$WAN_DECODE_DEPTH")
        fi
        components+=(--quality high)
    fi
    if [[ $mode == *profile ]]; then
        opts=(--ids i2v-07 --repeat 1 --enable-layerwise-nvtx-marker true)
        profiler=(nsys profile --sample=none --cpuctxsw=none --cuda-flush-interval=1000 --trace=cuda,nvtx --output="$out/trace")
    else
        opts=(--ids all --repeat 2 --step-trace --reference-pass)
    fi ;;
  *) exit 2 ;;
esac
high="$weights/transformer"
low="$weights/transformer_2"
if [[ $mode == mixed ]]; then
    if [[ $fp8 == transformer ]]; then
        high=/exp/weights/transformer
    else
        low=/exp/weights/transformer_2
    fi
fi
"${profiler[@]}" python -u "$script" --run-dir "$out" "${opts[@]}" \
    --model-path /models/Wan2.2-I2V-A14B-Diffusers --num-gpus 4 \
    --text-encoder-cpu-offload --pin-cpu-memory "${components[@]}" --vae-tiling true \
    --flow-shift 5 --boundary-ratio 0.9 --scheduler-class-override WanStepDistillScheduler \
    --ulysses-degree 4 --enable-cfg-parallel false --num-inference-steps 4 \
    --guidance-scale 1 --guidance-scale-2 1 --disable-conditioning-cache \
    --component-attention-backends.transformer.self sparge_sm120 \
    --component-attention-backends.transformer.cross torch_sdpa \
    --attention-backend-config stage1/head603020.json \
    --component-weights-paths.transformer "$high" \
    --component-weights-paths.transformer_2 "$low"
if [[ $mode == *profile ]]; then
    nsys export --type sqlite --output="$out/trace.sqlite" "$out/trace.nsys-rep"
fi
