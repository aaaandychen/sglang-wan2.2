#!/bin/bash
set -euo pipefail
cd /exp
if [[ ! -f .wan22-results ]]; then
    echo 'Use the wan22-i2v container from benchmark/wan22_i2v/setup.sh' >&2
    exit 1
fi
mode=${1:?choose layer, t5-layer, transport, snapshot, leader, leader-bf16, leader-whole, whole, resident, graph, graph-t5, tp2 or compile}
shift
mkdir -p audit
run=/exp/audit/$mode-$(date +%Y%m%dT%H%M%S)
mkdir "$run"
exec 9>run.lock
flock -n 9 || exit 2
exec >"$run/run.log" 2>&1
trap 'echo $? >"$run/exit"' EXIT
echo "$run" >"audit/$mode.latest"
extra=()
profiler=()
case "$mode" in
 original-steps)
    exec_args=(--original --step-trace --final-latents)
    python -u /sgl-workspace/sglang/benchmark/wan22_i2v/bench.py --run-dir "$run" "${exec_args[@]}" \
     --model-path /models/Wan2.2-I2V-A14B-Diffusers --num-gpus 4 --text-encoder-cpu-offload \
     --pin-cpu-memory --dit-layerwise-offload true --vae-tiling true --flow-shift 5 --boundary-ratio 0.9 \
     --ulysses-degree 2 --enable-cfg-parallel true --num-inference-steps 40 \
     --guidance-scale 3.5 --guidance-scale-2 3.5 --disable-conditioning-cache "$@"
    exit 0 ;;
 fp8-steps) off=(--dit-layerwise-offload true); extra=(--step-trace --final-latents) ;;
 t5-layer)
    off=(--dit-layerwise-offload true --layerwise-offload-components dit text_encoder)
    ;;
 transport)
    off=(--dit-layerwise-offload true)
    extra=(--component-residency text_encoder=snapshot-offload --text-encoder-precisions bf16 --wan-t5-fp32-on-device)
    ;;
 snapshot|leader|leader-bf16|leader-whole)
    off=(--dit-layerwise-offload true)
    if [[ "$mode" == leader-whole ]]; then
      off=(--dit-layerwise-offload false --dit-cpu-offload true)
    fi
    extra=(--component-residency text_encoder=snapshot-offload)
    if [[ "$mode" != snapshot ]]; then
      extra+=(--encoder-parallel replicate --wan-rank0-text-encoder)
    fi
    if [[ "$mode" == leader-bf16 ]]; then
      extra+=(--text-encoder-precisions bf16)
    fi
    ;;
 graph|graph-t5|graph-whole)
    off=(--dit-layerwise-offload true)
    if [[ "$mode" == "graph-t5" ]]; then
      off+=(--layerwise-offload-components dit text_encoder)
    fi
    if [[ "$mode" == graph-whole ]]; then
      off=(--dit-layerwise-offload false --dit-cpu-offload true --layerwise-offload-components text_encoder)
    fi
    extra=(--enable-breakable-cuda-graph true --bcg-text-buckets 512 --warmup-steps 4 --warmup-resolutions 1280x720 --warmup-num-frames 81
      --warmup-sampling-params '{"enable_sequence_shard":true,"guidance_scale":1.0,"guidance_scale_2":1.0,"num_inference_steps":4,"image_path":"/cases/images/i2v-07.png"}')
    ;;
 compile)
    off=(--dit-layerwise-offload true)
    export SGLANG_TORCH_COMPILE_MODE=default
    export TORCHINDUCTOR_COMPILE_THREADS=2
    extra=(--enable-torch-compile true --regional-compile true --warmup-mode off)
    ;;
 tp2)
    off=(--dit-layerwise-offload false --dit-cpu-offload false --layerwise-offload-components text_encoder)
    ULYSSES=2
    extra=(--tp-size 2)
    ;;
 profile)
    off=(--dit-layerwise-offload true)
    extra=(--enable-layerwise-nvtx-marker true)
    profiler=(nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --output="$run/trace")
    ;;
 layer) off=(--dit-layerwise-offload true) ;;
 whole) off=(--dit-layerwise-offload false --dit-cpu-offload true) ;;
 resident) off=(--dit-layerwise-offload false --dit-cpu-offload false) ;;
 *) exit 1 ;;
esac
"${profiler[@]}" python -u /sgl-workspace/sglang/benchmark/wan22_i2v/bench.py --run-dir "$run" \
 --model-path /models/Wan2.2-I2V-A14B-Diffusers --num-gpus 4 --text-encoder-cpu-offload \
 --pin-cpu-memory "${off[@]}" --vae-tiling true --flow-shift 5 --boundary-ratio 0.9 \
 --scheduler-class-override WanStepDistillScheduler --ulysses-degree "${ULYSSES:-4}" --enable-cfg-parallel false \
 --num-inference-steps 4 --guidance-scale 1 --guidance-scale-2 1 --disable-conditioning-cache \
 --component-attention-backends.transformer.self fp8_fa_sm120 \
 --component-attention-backends.transformer.cross torch_sdpa \
 --component-weights-paths.transformer /exp/weights/transformer \
 --component-weights-paths.transformer_2 /exp/weights/transformer_2 \
 --component-quantizations.transformer fp8 --component-quantizations.transformer_2 fp8 "${extra[@]}" "$@"
