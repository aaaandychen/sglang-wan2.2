# SPDX-License-Identifier: Apache-2.0
"""How many V tiles could a CTA-wide skip avoid? Offline analysis only."""

import argparse
from pathlib import Path

import torch
from layer_bench import pack, restore, sb, sr
from pv_bench import gate_inputs
from results import write
from wan_pv_sm120.api import pv_attention


@torch.inference_mode()
def probe(path, step, thresholds):
    xs = restore(path / f"step{step}-layer20.pt")
    q, k, _ = xs
    _, s, h, d = q.shape
    assert (s, h, d) == (75600, 10, 128)
    quantize, _ = sb._load_sm120_sage_ops()
    tensors = quantize(*pack(xs))
    plan = sr.route(q, k, 0.5)
    assert plan.counts is None
    n = s // 64  # No partial Q tile in the four-warp histogram.
    measured = {}
    for t in thresholds:
        counts = torch.empty((1, h, n + 1, 4), device=q.device, dtype=torch.int32)
        pv_attention(
            *tensors,
            plan.index,
            plan.capacity,
            block_sizes=sb._cached_block_sizes(s, q.device),
            backend="cute_dsl",
            softmax_scale=d**-0.5,
            pv_threshold=t,
            pv_counts=counts,
        )
        measured[t] = counts[0, :, :n].flatten(1)
    histogram = torch.zeros((len(thresholds), 5), dtype=torch.int64, device=q.device)
    mismatches = torch.zeros(len(thresholds), dtype=torch.int64, device=q.device)
    for start in range(0, n, 8):
        stop = min(n, start + 8)
        starts = torch.arange(start * 64, stop * 64, 16, device=q.device)
        _, scores, _, active, gap, _ = gate_inputs(tensors, plan, starts)
        del scores
        for i, t in enumerate(thresholds):
            take = active & (gap > -t)
            mismatches[i] += (
                take.sum(-1) != measured[t][:, start * 4 : stop * 4]
            ).sum()
            warps = take.view(h, stop - start, 4, plan.capacity).sum(2)
            for m in range(5):
                histogram[i, m] += (warps == m).sum()
    total = h * n * plan.capacity
    for t, bins, err in zip(thresholds, histogram.tolist(), mismatches.tolist()):
        assert sum(bins) == total
        assert err == 0, (step, t, err)
        yield dict(
            step=step + 1,
            tau=t,
            total=total,
            **{f"taking_{i}": c for i, c in enumerate(bins)},
            warp_skip=sum((4 - i) * c for i, c in enumerate(bins)) / (4 * total),
            all_skip=bins[0] / total,
            mixed=sum(bins[1:4]) / total,
            warp_count_mismatches=err,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    write(
        args.out / "pv_cta.csv",
        (r for step in (1, 2, 3) for r in probe(args.inputs, step, (8, 6, 4))),
    )
