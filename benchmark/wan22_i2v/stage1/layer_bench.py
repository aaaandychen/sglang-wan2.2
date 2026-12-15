# SPDX-License-Identifier: Apache-2.0
"""Stage 1 single-layer replay, with real post-exchange strides and tail masks."""

import argparse
import json
import statistics
from pathlib import Path

import torch
from sglang.kernels.ops.attention.fp8_fa_sm120 import fp8_attention
from sglang.multimodal_gen.runtime.layers.attention.backends import (
    sparge_sm120_router as sr,
)
from sglang.multimodal_gen.runtime.layers.attention.backends import (
    subblock_sparse_attn as sb,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse import (
    SubBlockRouter,
)


def restore(file):
    data = torch.load(file, map_location="cpu", weights_only=True)
    return tuple(
        torch.empty_strided(x.shape, stride, dtype=x.dtype, device="cuda").copy_(x)
        for x, stride in zip(data["qkv"], data["strides"])
    )


def pack(xs):
    return tuple(x.transpose(1, 2).contiguous() for x in xs)


def unpack(quant, s):
    q, k, v, qs, ks, vs = quant
    q = q.float() * qs.repeat_interleave(32, -1)[..., :s, None]
    k = k.float() * ks.repeat_interleave(64, -1)[..., :s, None]
    i = torch.arange(s, device=v.device)
    phys = (i // 16) * 16 + (i % 16 // 8) * 2 + (i // 2 % 4) * 4 + i % 2
    v = v.float().index_select(-1, phys).transpose(-1, -2) * vs[..., None, :]
    return q, k, v


def dense(xs):
    return fp8_attention(*(x[0] for x in xs), softmax_scale=128**-0.5)[0].unsqueeze(0)


def run_sparse(xs, plan):
    return sb._sm120_sage_fp8_sparse_attention(
        *xs, plan.index, plan.capacity, 128**-0.5, plan.counts
    )


def mask_for(plan, rows, g):
    index = plan.index[0, :, rows // 64]
    if plan.counts is not None:
        counts = plan.counts[0, :, rows // 64]
        index = index.masked_fill(
            torch.arange(plan.capacity, device=rows.device) >= counts[..., None], g
        )
    mask = torch.zeros((*index.shape[:-1], g + 1), device=rows.device, dtype=torch.bool)
    mask.scatter_(-1, index.long(), True)
    return mask[..., :g]


def reference(xs, rows, plan=None):
    q, k, v = xs
    s = k.shape[2]
    scores = (q[0, :, rows].float() @ k[0].float().transpose(-1, -2)) * (128**-0.5)
    probs = scores.softmax(-1)
    recall = 1.0
    if plan is not None:
        valid = mask_for(plan, rows, (s + 63) // 64).repeat_interleave(64, -1)[..., :s]
        recall = (valid * probs).sum(-1).mean().item()
        scores.masked_fill_(~valid, -torch.inf)
        probs = scores.softmax(-1)
    return probs @ v[0].float(), recall


def rel(x, y):
    return float((x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-9))


def timed(fn, flush, reps):
    for _ in range(2):
        fn()
    times = []
    for _ in range(reps):
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        flush.zero_()
        a.record()
        fn()
        b.record()
        times.append((a, b))
    torch.cuda.synchronize()
    vals = [a.elapsed_time(b) for a, b in times]
    return round(statistics.median(vals), 4)


def bench(args, path, flush):
    xs = restore(path)
    q, k, v = xs
    s = q.shape[1]
    g = (s + 63) // 64

    def measure(fn):
        return timed(fn, flush, args.reps)

    def report(**stats):
        with (args.out / "layers.jsonl").open("a") as f:
            print(json.dumps({"file": path.name, **stats}, allow_nan=False), file=f)
        print(path.name, stats, flush=True)

    print("inputs", q.shape, q.stride(), flush=True)
    quantize, attn = sb._load_sm120_sage_ops()
    qkv = pack(xs)
    quant = quantize(*qkv)
    deq = unpack(quant, s)
    rows = torch.linspace(0, s - 1, args.rows - 2, device=q.device).long()
    rows = torch.cat([rows, rows.new_tensor([s - 16, s - 15])])
    ref, _ = reference(qkv, rows)
    qref, _ = reference(deq, rows)
    base = dense(xs)
    baseline = measure(lambda: dense(xs))
    sizes = sb._cached_block_sizes(s, q.device)
    report(
        method="fp8_fa_sm120",
        ms=baseline,
        ref_err=rel(base[0, rows].transpose(0, 1), ref),
        quant_ref_err=rel(qref, ref),
        layout_ms=measure(lambda: pack(xs)),
        quant_ms=measure(lambda: quantize(*qkv)),
        out_ms=measure(lambda: qkv[0].transpose(1, 2).contiguous()),
        k_center_err=rel(
            deq[1],
            k.transpose(1, 2).float() - k.transpose(1, 2).float().mean(2, keepdim=True),
        ),
        v_err=rel(deq[2], qkv[2]),
        q_err=rel(deq[0], qkv[0]),
    )
    router = SubBlockRouter(n_k=4, n_q=4, block_size_k=64, budget_granularity=1)

    def pools():
        return sr.pool(q, 64)[0], sr.pool(k, 64)[0]

    pooled = pools()
    scores = sr.score(*pooled)
    report(
        method="selection",
        pool_ms=measure(pools),
        score_ms=measure(lambda: sr.score(*pooled)),
    )
    for pct in args.budgets:
        count = max(1, pct * g // 100)

        def sparge():
            return sr.route(q, k, pct / 100)

        def subblock():
            p = router.route(q, k, 1 - (count - 0.1) / g, 128**-0.5)
            return sr.BlockPlan(p.index, p.topk, None)

        def full():
            return sr.BlockPlan(
                torch.arange(g, dtype=torch.int32, device=q.device)
                .view(1, 1, 1, g)
                .expand(1, q.shape[2], g, g)
                .contiguous(),
                g,
                None,
            )

        for name, route in (
            [("all", full)]
            if pct == 100
            else [("meansim", sparge), ("subblock", subblock)]
        ):
            p = route()
            assert p.capacity == count, (p.capacity, count)

            def main():
                return attn(
                    *quant,
                    p.index,
                    p.capacity,
                    block_sizes=sizes,
                    q2k_block_nums=p.counts,
                    softmax_scale=128**-0.5,
                    backend="cute_dsl",
                )

            out = run_sparse(xs, p)
            assert torch.isfinite(out).all()
            probe = out[0, rows].transpose(0, 1)
            pruned, recall = reference(qkv, rows, p)
            qpruned, _ = reference(deq, rows, p)
            error = rel(probe, qpruned)
            stats = dict(
                method=name,
                pct=pct,
                count=count,
                keep=count / g,
                same_table_err=error,
                recall=recall,
                prune_err=rel(pruned, ref),
                vs_fp8=rel(out, base),
                vs_fp32=rel(probe, ref),
                kernel_ms=measure(main),
                route_ms=measure(route),
                ms=measure(lambda: run_sparse(xs, route())),
            )
            if name == "meansim":
                stats["topk_ms"] = measure(lambda: sr.select(scores, count))
            report(**stats)
            if error > 0.12:
                print("CHECK NUMERICS", error, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", nargs="+", type=int, default=[0, 3])
    parser.add_argument(
        "--budgets",
        nargs="+",
        type=int,
        default=[100, 50, 40, 30, 20, 10, 60, 70, 80, 90],
    )
    parser.add_argument("--rows", type=int, default=96)
    parser.add_argument("--reps", type=int, default=7)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision("highest")
    flush = torch.empty(192 << 20, device="cuda", dtype=torch.uint8)
    for step in args.steps:
        bench(args, args.inputs / f"step{step}-layer20.pt", flush)


if __name__ == "__main__":
    main()
