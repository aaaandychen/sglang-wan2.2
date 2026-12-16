# SPDX-License-Identifier: Apache-2.0
"""Benchmark the serial and pipelined low-bit exchanges before Sage attention.

Only the fixed 720p, 81-frame, four-rank schedule in head603020.json.
Use the installed FlashInfer Triton primitives to preserve reduction order,
K centering, V's 16-token permutation, and the native partial-block handling.
"""

import math

import torch
import torch.distributed as dist
from flashinfer.cute_dsl.sparse.bsa_utils import sage_quant_sm120 as sage
from sglang.multimodal_gen.runtime.layers.attention.backends import (
    sparge_sm120_exchange as exchange_ops,
)
from sglang.multimodal_gen.runtime.layers.attention.backends import (
    sparge_sm120_router as router,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.sparge_sm120_exchange import (
    BLOCK,
    CELLS,
    HEADS,
    LOCAL,
    PAD,
    SIZES,
    D,
    H,
    S,
    W,
    align,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn import (
    _cached_block_sizes,
    _load_sm120_sage_ops,
)
from sglang.multimodal_gen.runtime.layers.usp import (
    _usp_input_all_to_all_qkv,
    _usp_output_all_to_all,
)


def pack(xs, group, *, direct=False):
    if direct:
        return exchange_ops.pack(xs, group)
    seq = xs[0].shape[1]
    n = math.ceil(seq / BLOCK)
    qp, kp = (router.pool(x, BLOCK)[0] for x in xs[:2])
    q, k, v = (x.transpose(1, 2).contiguous() for x in xs)
    sizes = SIZES
    wire = torch.empty((W, HEADS, sum(sizes)), device=k.device, dtype=torch.uint8)
    q8, qs = sage.quantize_sage_q_sm120(q)
    k8 = torch.empty_like(k, dtype=torch.int8)
    v8 = torch.empty((1, H, D, n * BLOCK), dtype=torch.float8_e4m3fn, device=k.device)
    ks = torch.empty((1, H, n), dtype=torch.float32, device=k.device)
    vs = exchange_ops.quantize_kv(k, v, k8, v8, ks, group)
    # Layout per destination head: INT8 Q/K, physical FP8 V, FP32 scales,
    # BF16 pool vectors. V scale is already known globally.
    fields = (q8, k8, v8, qs, ks, qp, kp)
    for index, (buf, x) in enumerate(
        zip(wire.split(sizes, dim=-1), fields, strict=True)
    ):
        # On the last rank only clear the unused part of each field.
        # Physical V has a separate tail for every channel.
        if index == 2:
            buf = buf.view(W, HEADS, D, PAD)
            data = x.view(torch.uint8).view(W, HEADS, D, n * BLOCK)
        else:
            data = x.view(torch.uint8).view(W, HEADS, -1)
        used = data.shape[-1]
        buf[..., :used].copy_(data)
        if used < buf.shape[-1]:
            buf[..., used:].zero_()
    return wire, sizes, vs


def exchange(job, *, direct=False, compact=False):
    rank = dist.get_rank(job.group)
    with torch.cuda.nvtx.range("align"):
        xs = align(job)
    with torch.cuda.nvtx.range("quant_pool_pack"):
        wire, sizes, vs = pack(xs, job.group, direct=direct)
    with torch.cuda.nvtx.range("qkv_exchange"):
        recv = torch.empty_like(wire)
        dist.all_to_all_single(recv, wire, group=job.group)
    return unpack(recv, sizes, vs, rank * HEADS, compact=compact)


def unpack(recv, sizes, vs, start, *, compact=False):
    if compact:
        return exchange_ops.unpack(recv, sizes, vs, start)
    width = recv.shape[1]
    with torch.cuda.nvtx.range("unpack"):
        q, k, v, qs, ks, qp, kp = recv.split(sizes, dim=-1)

        def rows(buf, dtype, count, dim):
            return (
                buf.view(dtype)
                .transpose(0, 1)
                .reshape(width, -1, dim)[:, :count]
                .contiguous()
            )

        v = v.view(W, width, D, PAD).permute(1, 2, 0, 3).reshape(1, width, D, -1)
        payload = (
            rows(q, torch.int8, S, D).unsqueeze(0),
            rows(k, torch.int8, S, D).unsqueeze(0),
            v[..., : CELLS * BLOCK].contiguous().view(torch.float8_e4m3fn),
        )
        quant = (
            *payload,
            rows(qs, torch.float32, math.ceil(S / 128) * 4, 1).view(1, width, -1),
            rows(ks, torch.float32, CELLS, 1).view(1, width, -1),
            vs[:, start : start + width].contiguous(),
        )
        pools = tuple(rows(x, torch.bfloat16, CELLS, D) for x in (qp, kp))
    return quant, pools


def execute(job, verify=False, *, direct=False, compact=False):
    quant, pools = exchange(job, direct=direct, compact=compact)
    out = sparse(job, quant, pools, 0, verify)
    with torch.cuda.nvtx.range("output_exchange"):
        return _usp_output_all_to_all(out, head_dim=2)


def sparse(job, quant, pools, offset, verify=False):
    with torch.cuda.nvtx.range("select"):
        plan = router.select(
            router.score(*pools),
            max(1, int(job.keep * CELLS)),
            head_blocks=job.counts[offset : offset + pools[0].shape[0]],
            head_capacity=job.cap,
        )
    quantize, attend = _load_sm120_sage_ops()
    if verify:
        # Zero-cost check is not assumed. Only called before timing.
        q, k, v = _usp_input_all_to_all_qkv(*job.inputs)
        gold = quantize(*(x.transpose(1, 2).contiguous() for x in (q, k, v)))
        checks = [
            (x.view(torch.uint8) != y.view(torch.uint8)).any()
            for x, y in zip(quant, gold, strict=True)
        ]
        checks.extend(
            (x != router.pool(y, BLOCK)[0]).any()
            for x, y in zip(pools, (q, k), strict=True)
        )
        expected = router.route(
            q, k, job.keep, head_blocks=job.counts, head_capacity=job.cap
        )
        valid = torch.arange(job.cap, device=q.device) < expected.counts[..., None]
        checks.extend(
            [
                (plan.counts != expected.counts).any(),
                ((plan.index != expected.index) & valid).any(),
            ]
        )
        failed = torch.stack(checks).int()
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        if failed.any().item():
            names = [
                "q",
                "k",
                "v",
                "q_scale",
                "k_scale",
                "v_scale",
                "q_pool",
                "k_pool",
                "counts",
                "index",
            ]
            raise ValueError(
                [
                    label
                    for label, bad in zip(names, failed.tolist(), strict=True)
                    if bad
                ]
            )
    with torch.cuda.nvtx.range("sage"):
        out = attend(
            *quant,
            plan.index,
            plan.capacity,
            block_sizes=_cached_block_sizes(S, quant[0].device),
            q2k_block_nums=plan.counts,
            softmax_scale=job.scale,
            backend="cute_dsl",
        )
    return out.transpose(1, 2).contiguous()


def pipelined(job, groups=2, *, direct=False, compact=False):
    """One global KV statistic exchange, then per-destination head groups."""
    if compact:
        assert direct
        return exchange_ops.pipelined(job, groups)
    width = HEADS // groups
    assert groups > 1 and width * groups == HEADS
    rank = dist.get_rank(job.group)
    with torch.cuda.nvtx.range("align"):
        xs = align(job)
    with torch.cuda.nvtx.range("quant_pool_pack"):
        wire, sizes, vs = pack(xs, job.group, direct=direct)
    chunks = wire.view(W, groups, width, -1).transpose(0, 1)
    received = torch.empty_like(chunks, memory_format=torch.contiguous_format)
    returned = xs[0].new_empty((groups, W, LOCAL, width, D))
    chunks = chunks.contiguous()
    pending = [
        dist.all_to_all_single(received[g], chunks[g], group=job.group, async_op=True)
        for g in range(groups)
    ]
    outputs = []
    for g in range(groups):
        pending[g].wait()
        offset = g * width
        quant, pools = unpack(
            received[g], sizes, vs, HEADS * rank + offset, compact=compact
        )
        y = sparse(job, quant, pools, offset)
        outputs.append(
            dist.all_to_all_single(
                returned[g], y.view_as(returned[g]), group=job.group, async_op=True
            )
        )
    for work in outputs:
        work.wait()
    return returned.permute(2, 1, 0, 3, 4).reshape(1, LOCAL, H, D)
