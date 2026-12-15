# SPDX-License-Identifier: Apache-2.0
"""Cold-cache, paired PV kernel comparison. Input and block table are shared."""

import argparse
import importlib
import importlib.util
import sys
from itertools import permutations
from pathlib import Path

import torch
from layer_bench import pack, restore, sb, sr
from results import write
from sglang.multimodal_gen.runtime.models.dits.wan_tile import tile_order


def load_kernel(root, name):
    # Keep separate Python modules and compilation caches for each implementation.
    pkg = root / "wan_pv_sm120"
    spec = importlib.util.spec_from_file_location(name, pkg / "__init__.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return importlib.import_module(".api", name).pv_attention


@torch.inference_mode()
def trial(xs, kernels, step, tile, scratch):
    q, k, v = xs
    keep = 0.5
    if tile:
        order, _ = tile_order((21, 45, 80), (2, 4, 8), q.device)
        q, k, v = (x.index_select(1, order) for x in xs)
        keep = 0.45
    quantize, _ = sb._load_sm120_sage_ops()
    quant = quantize(*pack((q, k, v)))
    plan = sr.route(q, k, keep)
    sizes = sb._cached_block_sizes(q.shape[1], q.device)
    out = torch.empty_like(
        quant[0], dtype=torch.bfloat16, memory_format=torch.contiguous_format
    )

    def run(name):
        return kernels[name](
            *quant,
            plan.index,
            plan.capacity,
            block_sizes=sizes,
            q2k_block_nums=plan.counts,
            softmax_scale=128**-0.5,
            pv_threshold=6.0,
            backend="cute_dsl",
            out=out,
        )

    ref = run("original").clone()
    assert torch.isfinite(ref).all()
    for name in kernels:
        out.fill_(float("nan"))
        assert torch.equal(run(name), ref), (name, step, tile)
    for _ in range(3):
        for name in kernels:
            run(name)
    torch.cuda.synchronize()
    events = []
    # Each variant occupies each position equally often.
    for order in list(permutations(kernels)) * 2:
        times = {}
        for name in order:
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            scratch.zero_()
            a.record()
            run(name)
            b.record()
            times[name] = (a, b)
        events.append(times)
    torch.cuda.synchronize()
    for i, times in enumerate(events):
        yield dict(
            step=step + 1,
            layer=20,
            layout="volume" if tile else "raster",
            blocks=plan.capacity,
            tau=6,
            trial=i,
            order="/".join(times),
            **{name + "_ms": a.elapsed_time(b) for name, (a, b) in times.items()},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    for name in ("original", "deferred", "double"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    kernels = {
        k: load_kernel(getattr(args, k), "wan_pv_" + k)
        for k in ("original", "deferred", "double")
    }
    rows = []
    scratch = torch.empty(192 << 20, dtype=torch.uint8, device="cuda")
    for step in (2, 1, 3):
        xs = restore(args.inputs / f"step{step}-layer20.pt")
        for tile in (False, True):
            rows.extend(trial(xs, kernels, step, tile, scratch))
            print("verified", step + 1, tile, flush=True)
        del xs
    assert len(rows) == 72
    write(args.out, rows)
