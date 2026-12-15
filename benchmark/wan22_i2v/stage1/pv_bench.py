# SPDX-License-Identifier: Apache-2.0
"""Isolate the incremental cost and error of the second (PV) gate."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
from layer_bench import pack, rel, restore, run_sparse, sb, sr, unpack
from wan_pv_sm120.api import pv_attention


def gate_inputs(quant, plan, starts):
    # Float32 dot products on INT8 operands are exact at d=128.
    qi, ki, _, qs, ks, _ = quant
    rows = (starts[:, None] + torch.arange(16, device=ki.device)).flatten()
    score = qi[0, :, rows].float() @ ki[0].transpose(-2, -1).float()
    h, n, s = score.shape
    qs = qs[0, :, rows // 32]
    scale = torch.tensor(128**-0.5, device=ki.device) * math.log2(math.e)
    score = score * (
        ks[0].repeat_interleave(64, -1)[:, :s].unsqueeze(1) * (qs * scale).unsqueeze(-1)
    )
    score = score.view(h, -1, 16, s)
    maxima = (
        F.pad(score, (0, (-s) % 64), value=-torch.inf).unflatten(-1, (-1, 64)).amax(-1)
    )
    ids = plan.index[0, :, starts // 64].long()
    capacity = ids.shape[-1]
    count = (
        plan.counts[0, :, starts // 64]
        if plan.counts is not None
        else torch.full_like(ids[..., 0], capacity)
    )
    order = count[..., None] - 1 - torch.arange(capacity, device=ki.device)
    active = order >= 0
    ids = ids.gather(-1, order.clamp_min(0)).masked_fill(~active, 0)
    peaks = maxima.gather(-1, ids.unsqueeze(2).expand(-1, -1, 16, -1))
    prev = F.pad(peaks.cummax(-1).values[..., :-1], (1, 0), value=-torch.inf)
    return rows, score, ids, active, (peaks - prev).amax(2), maxima.shape[-1]


def reference(quant, plan, starts, threshold, prefix):
    rows, score, ids, active, gap, blocks = gate_inputs(quant, plan, starts)
    h, groups, warp_size, s = score.shape
    n = groups * warp_size
    _, _, v = unpack(quant, s)
    retain = active & ((gap > -threshold) | (ids < prefix))
    mask = torch.zeros(
        (*ids.shape[:-1], blocks + 1), dtype=torch.bool, device=score.device
    )
    mask.scatter_(-1, ids.masked_fill(~retain, blocks), True)
    valid = mask.repeat_interleave(64, -1)[..., :s]
    scores = score.masked_fill(~valid.unsqueeze(2), -torch.inf).reshape(h, n, s)
    return rows, retain.sum(-1), (scores * math.log(2)).softmax(-1) @ v[0].float()


def benchmark(args, path):
    q, k, v = xs = restore(path)
    quantize, base = sb._load_sm120_sage_ops()
    quant = quantize(*pack(xs))
    _, s, h, _ = q.shape
    assert s == 75600
    g = math.ceil(s / 64)
    opts = {"prefix_tokens": args.prefix}
    plan = sr.route(q, k, args.keep, **opts)
    sizes = sb._cached_block_sizes(s, q.device)
    counts = torch.empty((1, h, g, 4), device=q.device, dtype=torch.int32)
    starts = torch.tensor(
        [0, 16, 32, 48, 3200, 3696, 18112, 37040, 53168, 75584], device=q.device
    )

    def evaluate(t, stats=None, all_in=False):
        if all_in:
            p = sr.route(q, k, args.keep, **opts)
            if not t:
                return run_sparse(xs, p)
            src = quantize(*pack(xs))
        else:
            p, src = plan, quant
        kwargs = dict(
            block_sizes=sizes,
            softmax_scale=128**-0.5,
            q2k_block_nums=p.counts,
            backend="cute_dsl",
        )
        if not t:
            return base(*src, p.index, p.capacity, **kwargs)
        out = pv_attention(
            *src,
            p.index,
            p.capacity,
            **kwargs,
            pv_threshold=t,
            pv_counts=stats,
            pv_prefix=math.ceil(args.prefix / 64),
        )
        return out.transpose(1, 2).contiguous() if all_in else out

    ref = evaluate(0)
    rates = [0, 1e5, *args.thresholds]
    records = []
    for t in rates:
        rec = dict(file=path.name, pv=t, keep=args.keep, prefix=args.prefix)
        if t:
            counts.fill_(-1)
            out = evaluate(t, counts)
            plain = evaluate(t)
            assert torch.equal(out, plain)
            assert torch.isfinite(out).all()
            rows, expected, answer = reference(
                quant, plan, starts, t, math.ceil(args.prefix / 64)
            )
            actual = counts[0, :, starts // 64, (starts // 16) % 4]
            err = rel(out[0, :, rows], answer)
            assert torch.equal(actual.long(), expected), (
                t,
                int((actual != expected).sum()),
                actual[0],
                expected[0],
            )
            assert err < 0.02, err
            if t == 1e5:
                assert torch.equal(ref, out), rel(out, ref)
            valid = counts.flatten(2)[..., : s // 16]
            total = (
                valid.numel() * plan.capacity
                if plan.counts is None
                else plan.counts.repeat_interleave(4, -1)[..., : s // 16].sum().item()
            )
            assert valid.min() >= 1 and valid.max() <= plan.capacity
            rec.update(
                skip=1.0 - valid.sum().item() / total,
                relative_l2=rel(out, ref),
                reference_relative_l2=err,
                warp_checks=expected.numel(),
            )
        records.append(rec)
        print("checked", rec, flush=True)
    scratch = torch.empty(192 << 20, device=q.device, dtype=torch.uint8)
    for full in (False, True):
        for rate in rates:
            evaluate(rate, all_in=full)
        torch.cuda.synchronize()
        events = {t: [] for t in rates}
        for rep in range(args.reps):
            shift = rep % len(rates)
            for rate in rates[shift:] + rates[:shift]:
                a, b = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                scratch.zero_()
                a.record()
                evaluate(rate, all_in=full)
                b.record()
                events[rate].append((a, b))
        torch.cuda.synchronize()
        for rec in records:
            times = [a.elapsed_time(b) for a, b in events[rec["pv"]]]
            rec["total_ms" if full else "main_ms"] = median(times)
    with (args.out / "pv.jsonl").open("a") as f:
        for r in records:
            print(json.dumps(r, allow_nan=False), file=f)
    print("DONE", path.name, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--thresholds", type=float, nargs="+", default=[50, 12, 8, 6, 4, 2, 1]
    )
    parser.add_argument("--steps", nargs="+", type=int, default=[1, 2, 3, 0])
    parser.add_argument("--prefix", type=int, default=0)
    parser.add_argument("--keep", type=float, default=0.5)
    parser.add_argument("--reps", type=int, default=9)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision("highest")
    for step in args.steps:
        benchmark(args, args.inputs / f"step{step}-layer20.pt")


if __name__ == "__main__":
    main()
