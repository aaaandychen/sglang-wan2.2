# SPDX-License-Identifier: Apache-2.0
"""Four-way Wan I2V Ulysses with pre-exchange Sage quantization.

One local shard is [1,18900,40,128]. A peer exchange aligns its quantization
blocks without padding the DiT. A destination receives 10 heads in groups
of two, in rank order. Only the wire slots contain full padding. Restore the
native lengths before selection and return the original BF16 shard shape.
"""

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from flashinfer.cute_dsl.sparse.bsa_utils import sage_quant_sm120 as sage
from sglang.multimodal_gen.runtime.layers.attention.backends import (
    sparge_sm120_router as router,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn import (
    _cached_block_sizes,
    _load_sm120_sage_ops,
)

S, H, D, W = 75600, 40, 128, 4
LOCAL = S // W
HEADS = H // W
CHUNK = 256
PAD = math.ceil(LOCAL / CHUNK) * CHUNK
BLOCK = 64
CAP = PAD // BLOCK
CELLS = math.ceil(S / BLOCK)


@dataclass(frozen=True)
class Exchange:
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    group: dist.ProcessGroup
    keep: float
    counts: tuple[int, ...]
    cap: int
    scale: float


def align(job):
    # Move only the 44, 88, 132 boundary tokens from ranks 1,2,3 to
    # their left neighbors. FFN and the output exchange stay evenly sharded.
    rank = dist.get_rank(job.group)
    shift = PAD - LOCAL
    outgoing = rank * shift
    incoming = (rank + 1) * shift if rank < W - 1 else 0
    ops = []
    if outgoing:
        send = torch.stack([x[0, :outgoing] for x in job.inputs])
        ops.append(
            dist.P2POp(
                dist.isend,
                send,
                dist.get_global_rank(job.group, rank - 1),
                group=job.group,
            )
        )
    if incoming:
        recv = job.inputs[0].new_empty((3, incoming, H, D))
        ops.append(
            dist.P2POp(
                dist.irecv,
                recv,
                dist.get_global_rank(job.group, rank + 1),
                group=job.group,
            )
        )
    for request in dist.batch_isend_irecv(ops):
        request.wait()
    local = tuple(x[:, outgoing:] for x in job.inputs)
    if incoming:
        local = tuple(
            torch.cat([x, tail.unsqueeze(0)], 1)
            for x, tail in zip(local, recv, strict=True)
        )
    return local


def statistics(k, v, group):
    # Match the native 256-row partials and their final reduction exactly.
    # The last rank has 18,768 real tokens, still 74 statistics chunks.
    seq = k.shape[2]
    parts = PAD // CHUNK
    assert math.ceil(seq / CHUNK) == parts
    stats = torch.empty((2, 1, H, parts, D), dtype=torch.float32, device=k.device)
    p, m = stats.unbind()
    sage._sage_kv_stats_partial_kernel[(parts, D // 32, H)](
        k,
        v,
        p,
        m,
        *k.stride()[:3],
        *v.stride()[:3],
        *p.stride()[:3],
        seq,
        H,
        1,
        HEAD_DIM=D,
        CHUNK_SIZE=CHUNK,
        DIM_TILE=32,
        num_warps=8,
    )
    gathered = stats.new_empty((W * 2, 1, H, parts, D))
    dist.all_gather_into_tensor(gathered, stats, group=group)
    merged = (
        gathered.view(W, 2, 1, H, parts, D)
        .permute(1, 2, 3, 0, 4, 5)
        .reshape(2, 1, H, W * parts, D)
    )
    p, m = merged.unbind()
    center = k.new_empty((1, H, D))
    scale = p.new_empty((1, H, D))
    sage._sage_kv_stats_finalize_kernel[(D // 32, H)](
        p,
        m,
        center,
        scale,
        *p.stride()[:3],
        *center.stride()[:2],
        *scale.stride()[:2],
        W * parts,
        S,
        H,
        1,
        DIM_TILE=32,
        REDUCE_TILE=16,
        SCALE_MAX=sage.SAGE_V_SCALE_MAX,
        num_warps=4,
    )
    return center, scale


SIZES = (
    PAD * D,  # Q, K: one byte per channel
    PAD * D,
    PAD * D,  # V: channel-major, Sage physical token order
    (PAD // 32) * 4,  # FP32 scales per Q32 and K64
    CAP * 4,
    CAP * D * 2,  # BF16 means per Q64 and K64
    CAP * D * 2,
)


def quantize_kv(k, v, k8, v8, ks, group):
    seq = k.shape[2]
    n = math.ceil(seq / BLOCK)
    with torch.cuda.nvtx.range("statistics"):
        center, vs = statistics(k, v, group)
    sage._quantize_sage_kv_kernel[(n, H, 1)](
        k,
        v,
        center,
        vs,
        k8,
        v8,
        ks,
        *k.stride()[:3],
        *v.stride()[:3],
        *center.stride()[:2],
        *vs.stride()[:2],
        *k8.stride()[:3],
        *v8.stride()[:3],
        *ks.stride()[:2],
        seq,
        1,
        HEAD_DIM=D,
        BLOCK_SIZE=BLOCK,
        num_warps=8,
    )
    return vs


def pack(xs, group):
    # Quantize directly into destination slots. The last dimension is
    # contiguous, but the other dimensions can have arbitrary input strides.
    seq = xs[0].shape[1]
    n = math.ceil(seq / BLOCK)
    qp, kp = (router.pool(x, BLOCK)[0] for x in xs[:2])
    q, k, v = (x.transpose(1, 2) for x in xs)
    wire = torch.empty((W, HEADS, sum(SIZES)), device=k.device, dtype=torch.uint8)
    # Each head has its own fixed slot. Keep physical V channel-major.
    # Unused tails on rank 3 must never send uninitialized bytes.
    a, b, c, d, e, _, _ = wire.split(SIZES, dim=-1)
    q8, k8 = (field.view(torch.int8).view(1, H, PAD, D) for field in (a, b))
    v8 = c.view(torch.float8_e4m3fn).view(1, H, D, PAD)
    qs, ks = (field.view(torch.float32).view(1, H, -1) for field in (d, e))
    nq = math.ceil(seq / 128) * 4
    if seq < PAD:
        q8[:, :, seq:].zero_()
        k8[:, :, seq:].zero_()
        v8[..., n * BLOCK :].zero_()
        qs[..., nq:].zero_()
        ks[..., n:].zero_()
    sage._quantize_sage_q_kernel[(nq, H, 1)](
        q,
        q8,
        qs,
        *q.stride()[:3],
        *q8.stride()[:3],
        *qs.stride()[:2],
        seq,
        1,
        HEAD_DIM=D,
        GROUP_SIZE=sage.SAGE_Q_GROUP_SIZE,
        num_warps=8,
    )
    vs = quantize_kv(k, v, k8, v8, ks, group)
    for buf, pool in zip(wire.split(SIZES, dim=-1)[-2:], (qp, kp), strict=True):
        data = pool.view(torch.uint8).view(W, HEADS, -1)
        used = data.shape[-1]
        buf[..., :used].copy_(data)
        if used < buf.shape[-1]:
            buf[..., used:].zero_()
    return wire, SIZES, vs


@triton.jit
def _compact_qkv(
    Wire,
    Q,
    K,
    V,
    SLOT: tl.constexpr,
    ROWS: tl.constexpr,
    FULL: tl.constexpr,
    VLEN: tl.constexpr,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    # Receive order [src, head, slot]. Q/K run down the token axis,
    # V runs down channels with the Sage 16-lane permutation intact.
    h = tl.program_id(1)
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    src_slot = ((i // (ROWS * DIM)) * WIDTH + h) * SLOT
    at = src_slot + i % (ROWS * DIM)
    valid = i < FULL * DIM
    dst = h * FULL * DIM + i
    tl.store(Q + dst, tl.load(Wire + at, valid, 0), valid)
    tl.store(K + dst, tl.load(Wire + at + ROWS * DIM, valid, 0), valid)
    channel, token = i // VLEN, i % VLEN
    src_slot = ((token // ROWS) * WIDTH + h) * SLOT
    at = src_slot + (2 * DIM + channel) * ROWS + token % ROWS
    valid = i < VLEN * DIM
    tl.store(V + h * VLEN * DIM + i, tl.load(Wire + at, valid, 0), valid)


def compact_payload(recv):
    _, width, slot = recv.shape
    assert recv.is_contiguous() and recv.dtype == torch.uint8
    q = recv.new_empty((1, width, S, D))
    k = torch.empty_like(q)
    v = recv.new_empty((1, width, D, CELLS * BLOCK))
    _compact_qkv[(triton.cdiv(CELLS * BLOCK * D, 512), width)](
        recv, q, k, v, slot, PAD, S, CELLS * BLOCK, D, width, 512
    )
    return q.view(torch.int8), k.view(torch.int8), v.view(torch.float8_e4m3fn)


def unpack(recv, sizes, vs, start):
    width = recv.shape[1]
    with torch.cuda.nvtx.range("unpack"):
        _, _, _, qs, ks, qp, kp = recv.split(sizes, dim=-1)

        def rows(buf, dtype, count, dim):
            return (
                buf.view(dtype)
                .transpose(0, 1)
                .reshape(width, -1, dim)[:, :count]
                .contiguous()
            )

        payload = compact_payload(recv)
        quant = (
            *payload,
            rows(qs, torch.float32, math.ceil(S / 128) * 4, 1).view(1, width, -1),
            rows(ks, torch.float32, CELLS, 1).view(1, width, -1),
            vs[:, start : start + width].contiguous(),
        )
        pools = tuple(rows(x, torch.bfloat16, CELLS, D) for x in (qp, kp))
    return quant, pools


def sparse(job, quant, pools, offset):
    with torch.cuda.nvtx.range("select"):
        plan = router.select(
            router.score(*pools),
            max(1, int(job.keep * CELLS)),
            head_blocks=job.counts[offset : offset + pools[0].shape[0]],
            head_capacity=job.cap,
        )
    _, attend = _load_sm120_sage_ops()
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


def pipelined(job: Exchange, groups: int = 5):
    if groups != 5 or dist.get_world_size(job.group) != W or len(job.counts) != HEADS:
        raise ValueError("Expected five groups and ten local head budgets on Ulysses4")
    if any(
        x.shape != (1, LOCAL, H, D)
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or x.stride(-1) != 1
        for x in job.inputs
    ):
        raise ValueError("Expected BF16 Wan QKV shards with contiguous channels")
    width = HEADS // groups
    rank = dist.get_rank(job.group)
    with torch.cuda.nvtx.range("align"):
        xs = align(job)
    with torch.cuda.nvtx.range("quant_pool_pack"):
        wire, sizes, vs = pack(xs, job.group)
    del xs  # Peer-aligned BF16 rows can be recycled for receive buffers.
    chunks = wire.view(W, groups, width, -1).transpose(0, 1)
    received = torch.empty_like(chunks, memory_format=torch.contiguous_format)
    returned = job.inputs[0].new_empty((groups, W, LOCAL, width, D))
    # The list collective accepts each destination's contiguous head group.
    # Avoid a full wire transpose before enqueueing the first collective.
    pending = [
        dist.all_to_all(
            list(received[g].unbind()),
            list(chunks[g].unbind()),
            group=job.group,
            async_op=True,
        )
        for g in range(groups)
    ]
    outputs = []
    for g in range(groups):
        pending[g].wait()
        offset = g * width
        quant, pools = unpack(received[g], sizes, vs, HEADS * rank + offset)
        y = sparse(job, quant, pools, offset)
        outputs.append(
            dist.all_to_all_single(
                returned[g], y.view_as(returned[g]), group=job.group, async_op=True
            )
        )
    for work in outputs:
        work.wait()
    return returned.permute(2, 1, 0, 3, 4).reshape(1, LOCAL, H, D)
