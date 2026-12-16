#!/usr/bin/env bash
# Run inside the wan22-i2v container created by ../setup.sh. One task per call.
set -euo pipefail
cd /sgl-workspace/sglang/benchmark/wan22_i2v
export CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/sgl-workspace/sglang/python:$PWD
[[ -f /exp/.wan22-results ]] || exit 1
mode=${1:?capture, layer, edge, verify, pv-bench, pv-test, pv-profile, pv-hardware, pv-pair, pv-cta, pv-export, study, head-pair, formal, profile, test, quality or quality-all}
id=${2:?fresh result directory name}
shift 2
[[ $id =~ ^[a-zA-Z0-9_-]+$ ]] || exit 1
exec 9>/exp/run.lock
flock -n 9 || { echo 'GPU experiment already in progress' >&2; exit 2; }
base=/exp/stage1
out=$base/$id
mkdir -p "$base"
mkdir "$out"
echo "$out"
exec >"$out/log" 2>&1
trap 'echo $? >"$out/exit"' EXIT
# Build into this job's private artifact directory, never site-packages.
if [[ $mode == pv-* || ( $mode != quality* && ( ${1:-} == pv_* || ${2:-} == pv_* ) ) ]]; then
    python stage1/build_pv.py "$out/build"
    export PYTHONPATH="$out/build:$PYTHONPATH"
fi
case "$mode" in
    pv-hardware)
        export CUDA_VISIBLE_DEVICES=0 CUTE_DSL_KEEP=cubin CUTE_DSL_DUMP_DIR="$out"
        case "${1:?Specify a hardware variant}" in
            original) patches=() ;;
            reuse|three|double)
                patches=(reuse_smem)
                if [[ $1 == three ]]; then patches+=(three_ctas); fi
                if [[ $1 == double ]]; then patches+=(double_kv); fi ;;
            defer_v|early_v|fma) patches=("$1") ;;
            *) echo "Unknown hardware variant $1" >&2; exit 1 ;;
        esac
        for change in "${patches[@]}"; do
            patch --batch --fuzz=0 -d "$out/build/wan_pv_sm120" -p1 < "stage1/$change.patch"
        done
        echo "$1" > "$out/variant"
        python -u stage1/pv_bench.py --inputs "$base/${2:-capture}" --out "$out" --steps 2 1 3 --thresholds 6 2
        python -m pytest -q -p no:cacheprovider stage1/test_pv.py
        python -u stage1/pv_export.py --inputs "$base/${2:-capture}" --out "$out"
        exit 0 ;;
    pv-export)
        export CUDA_VISIBLE_DEVICES=0
        python -u stage1/pv_export.py --inputs "$base/${1:-capture}" --out "$out"
        exit 0 ;;
    pv-cta)
        export CUDA_VISIBLE_DEVICES=0
        python -u stage1/pv_cta.py --inputs "$base/${1:-capture}" --out "$out"
        exit 0 ;;
    pv-profile)
        export CUDA_VISIBLE_DEVICES=0
        nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda,nvtx --sample=none --cpuctxsw=none --output="$out/pv" python -u stage1/profile_pv.py --inputs "$base/${1:-capture}" --repeats 10
        nsys export --type sqlite --output "$out/pv.sqlite" "$out/pv.nsys-rep"
        exit 0 ;;
    pv-test)
        export CUDA_VISIBLE_DEVICES=0
        python -m pytest -q -p no:cacheprovider stage1/test_router.py stage1/test_pv.py
        exit 0 ;;
    pv-bench)
        export CUDA_VISIBLE_DEVICES=0
        python -u stage1/pv_bench.py --inputs "$base/${1:-capture}" --out "$out"
        exit 0 ;;
    test) python stage1/test_router.py; exit 0 ;;
    layer|edge|verify|variable)
        export CUDA_VISIBLE_DEVICES=0
        case "$mode" in
            layer) run=(layer_bench.py --steps 0 3 1 2) ;;
            edge) run=(edge.py) ;;
            variable) run=(verify_variable.py) ;;
            verify) run=(verify_layout.py) ;;
        esac
        python -u "stage1/${run[0]}" "${run[@]:1}" --inputs "$base/${1:-capture}" --out "$out"
        exit 0 ;;
    quality|quality-all)
        export CUDA_VISIBLE_DEVICES=0 TORCH_HOME="$base/metrics"
        export PYTHONPATH="$base/metrics/packages:$PYTHONPATH"
        ref=${1:?reference id}
        shift
        flags=()
        if [[ $mode == quality-all ]]; then
            flags+=(--include-repeats)
        fi
        python -u stage1/quality.py "${flags[@]}" --out "$out" --baseline "$base/$ref" --runs "${@/#/$base/}"
        exit 0 ;;
esac
backend=sparge_sm120
opts=()
profiler=()
case "$mode" in
    capture)
        export WAN_CAPTURE_PATH="$out"
        backend=fp8_fa_sm120
        script=stage1/capture.py
        opts=(--ids i2v-07 --repeat 1) ;;
    pv-pair)
        script=stage1/experiment.py
        opts=(--matrix "stage1/${1:-pv_pair}.json" --step-trace --enable-layerwise-nvtx-marker true)
        if [[ -n ${2:-} ]]; then
            opts+=(--attention-backend-config "stage1/$2.json")
        fi
        profiler=(nsys profile --cuda-flush-interval="${WAN_NSYS_FLUSH_MS:-1000}" --sample=none --cpuctxsw=none --trace=cuda,nvtx --output="$out/trace") ;;
    head-pair)
        script=stage1/experiment.py
        opts=(--pair-heads "stage1/${1:?policy name}.json" --step-trace --attention-backend-config stage1/volume45.json) ;;
    study)
        script=stage1/experiment.py
        opts=(--matrix "stage1/${1:?matrix name}.json" --step-trace --save-latents)
        if [[ -n ${2:-} ]]; then
            opts+=(--attention-backend-config "stage1/$2.json")
        fi ;;
    formal|profile)
        if [[ ${1:?dense or config name} == dense ]]; then
            script=bench.py
            backend=fp8_fa_sm120
        else
            script=stage1/serve_bench.py
            opts=(--attention-backend-config "stage1/$1.json")
        fi
        if [[ $mode == formal ]]; then
            opts+=(--ids all --repeat 2 --step-trace --reference-pass)
        else
            opts+=(--ids i2v-07 --repeat 1 --enable-layerwise-nvtx-marker true)
            profiler=(nsys profile --cuda-flush-interval="${WAN_NSYS_FLUSH_MS:-1000}" --sample=none --cpuctxsw=none --trace=cuda,nvtx --output="$out/trace")
        fi ;;
    *) echo "Unknown experiment $mode" >&2; exit 1 ;;
esac
"${profiler[@]}" python -u "$script" --run-dir "$out" "${opts[@]}" \
    --model-path /models/Wan2.2-I2V-A14B-Diffusers --num-gpus 4 \
    --text-encoder-cpu-offload --pin-cpu-memory --dit-layerwise-offload true \
    --layerwise-offload-components dit text_encoder --vae-tiling true \
    --flow-shift 5 --boundary-ratio 0.9 --scheduler-class-override WanStepDistillScheduler \
    --ulysses-degree 4 --enable-cfg-parallel false --num-inference-steps 4 \
    --guidance-scale 1 --guidance-scale-2 1 --disable-conditioning-cache \
    --component-attention-backends.transformer.self "$backend" \
    --component-attention-backends.transformer.cross torch_sdpa \
    --component-weights-paths.transformer /exp/weights/transformer \
    --component-weights-paths.transformer_2 /exp/weights/transformer_2 \
    --component-quantizations.transformer fp8 --component-quantizations.transformer_2 fp8
if [[ $mode == profile || $mode == pv-pair ]]; then
    nsys export --type sqlite --output "$out/trace.sqlite" "$out/trace.nsys-rep"
fi
