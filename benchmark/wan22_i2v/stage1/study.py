# SPDX-License-Identifier: Apache-2.0
"""Paired query sampling: each layout receives exactly the same original queries."""

import json

import torch
from sglang.multimodal_gen.runtime.layers.attention.backends import (
    sparge_sm120_router as sr,
)
from sglang.multimodal_gen.runtime.layers.attention.backends import (
    subblock_sparse_attn as sb,
)
from sglang.multimodal_gen.runtime.models.dits.wan_tile import tile_order


def held_mass(p, selected, ranked_cols):
    flat = selected.unsqueeze(-1).expand(-1, -1, -1, 64).flatten(2)[:, :, : p.size(-1)]
    if ranked_cols is not None:
        flat = flat.index_select(-1, ranked_cols)
    kept = p * flat
    mass = kept.sum(-1)
    return mass, kept / mass.clamp_min(1e-20).unsqueeze(-1)


def error(x, ref):
    return (x - ref).norm(dim=(-2, -1)) / ref.norm(dim=(-2, -1)).clamp_min(1e-12)


def study(out, name, rank, step, layer, xs, run_dense):
    q, k, v = xs
    _, s, h, d = q.shape
    assert s == 75600 and h == 10 and d == 128
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    events[0].record()
    dense = run_dense(q[0], k[0], v[0]).unsqueeze(0)
    events[1].record()
    plan = sr.route(q, k, 0.5)
    sp = sb._sm120_sage_fp8_sparse_attention(
        q, k, v, plan.index, plan.capacity, d**-0.5
    )
    events[2].record()
    rows = (
        torch.arange(48, device=q.device) * s // 48
        + (31 * layer + step * 131 + 499) % 1575
    )
    v_heads = v[0].transpose(0, 1)
    scores = q[0, rows].transpose(0, 1).float() @ k[0].permute(1, 2, 0).float()
    p = (scores * (d**-0.5)).softmax(-1)
    ref = p @ v_heads.float()
    metrics = {
        "vs_dense": error(
            sp[0].transpose(0, 1).float(), dense[0].transpose(0, 1).float()
        )
    }
    for label, tile in (
        ("raster", None),
        ("spatial", (1, 8, 8)),
        ("volume", (2, 4, 8)),
    ):
        if tile is None:
            x, y, loc, inv = q, k, rows, None
        else:
            perm, inv = tile_order((21, 45, 80), tile, q.device)
            x, y, loc = q.index_select(1, perm), k.index_select(1, perm), inv[rows]
        _, sq = sr.pool(x, 64, similarity=True)
        _, sk = sr.pool(y, 64, center=True, similarity=True)
        metrics[label + "_qsim"] = sq.mean(-1)
        metrics[label + "_ksim"] = sk.mean(-1)
        # Use precisely the production score path, then gather sampled rows.
        a = sr.pool(x, 64)[0]
        b = sr.pool(y, 64)[0]
        logits = sr.score(a, b)[:, loc // 64].contiguous()
        g = logits.size(-1)
        for pct in (30, 50, 70):
            indices = sr.select(logits, g * pct // 100).index[0]
            selected = torch.zeros_like(logits, dtype=torch.bool).scatter_(
                -1, indices.long(), True
            )
            mass, weights = held_mass(p, selected, inv)
            metrics[f"{label}_{pct}_recall"] = mass.mean(-1)
            metrics[f"{label}_{pct}_err"] = error(weights @ v_heads.float(), ref)
            if pct == 50 and tile is None:
                selected[:, :, :57] = True
                metrics["prefix_keep"] = selected.float().mean((1, 2))
                mass, weights = held_mass(p, selected, None)
                metrics["prefix_recall"] = mass.mean(-1)
                metrics["prefix_err"] = error(weights @ v_heads.float(), ref)
    columns = torch.stack(list(metrics.values())).cpu().tolist()
    row = dict(
        case=name,
        rank=rank,
        step=step,
        layer=layer,
        dense_ms=events[0].elapsed_time(events[1]),
        sparse_ms=events[1].elapsed_time(events[2]),
        keep=plan.capacity / g,
        **dict(zip(metrics, columns)),
    )
    with (out / f"audit-{rank}.jsonl").open("a") as f:
        print(json.dumps(row, allow_nan=False), file=f)
    return dense
