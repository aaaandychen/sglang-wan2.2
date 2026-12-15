# SPDX-License-Identifier: Apache-2.0
"""Profile the same post-A2A Sage kernel with and without the PV gate. GPU 0."""

import argparse
from pathlib import Path

import torch
from layer_bench import pack, restore, sb, sr
from wan_pv_sm120.api import pv_attention


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--step", type=int, default=2)
    p.add_argument("--rates", nargs="+", type=float, default=[0, 50, 8, 6, 4, 2])
    p.add_argument("--repeats", type=int, default=1)
    args = p.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one profiling GPU")
    q, k, v = xs = restore(args.inputs / f"step{args.step}-layer20.pt")
    quantize, base = sb._load_sm120_sage_ops()
    plan = sr.route(q, k, 0.5)
    inputs = (*quantize(*pack(xs)), plan.index, plan.capacity)
    kw = dict(
        block_sizes=sb._cached_block_sizes(q.shape[1], q.device),
        softmax_scale=128**-0.5,
        backend="cute_dsl",
    )
    out = torch.empty_like(inputs[0], dtype=torch.bfloat16)

    def run(t):
        if not t:
            base(*inputs, **kw, out=out)
        else:
            pv_attention(*inputs, **kw, out=out, pv_threshold=t)

    stream = torch.cuda.current_stream()
    for _ in range(3):
        for t in args.rates:
            run(t)
    stream.synchronize()
    print("MEASURE", args.rates, flush=True)
    torch.cuda.cudart().cudaProfilerStart()
    for _ in range(args.repeats):
        for t in args.rates:
            with torch.cuda.nvtx.range(f"pv_tau_{t:g}"):
                run(t)
    stream.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    assert torch.isfinite(out).all()


if __name__ == "__main__":
    main()
