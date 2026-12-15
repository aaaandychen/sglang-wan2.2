# SPDX-License-Identifier: Apache-2.0
"""MeanSim first-stage routing (SpargeAttn, arXiv:2502.18137).

Independent Q64/K64 implementation for FlashInfer. No differential LUT,
upstream CUDA extension, second-stage PV pruning, or duplicate INT8 packing.
"""

import math
from functools import lru_cache
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse.kernels import (
    fused_pool,
)


class BlockPlan(NamedTuple):
    index: torch.Tensor
    capacity: int
    counts: torch.Tensor | None


@triton.jit
def _mean_sim(
    X,
    Mean,
    Out,
    Sim,
    S,
    H,
    stride_s,
    stride_h,
    CENTER: tl.constexpr,
    G: tl.constexpr,
    B: tl.constexpr,
):
    block = tl.program_id(0)
    h = tl.program_id(1)
    t = block * B + tl.arange(0, B)
    d = tl.arange(0, 128)
    x = tl.load(
        X + t[:, None] * stride_s + h * stride_h + d[None, :],
        mask=t[:, None] < S,
        other=0.0,
    ).to(tl.float32)
    if CENTER:
        x = tl.where(t[:, None] < S, x - tl.load(Mean + h * 128 + d)[None, :], 0.0)
    count = tl.minimum(S - block * B, B)
    pool = tl.sum(x, 0) / count
    tl.store(Out + (h * G + block) * 128 + d, pool)
    # Mean of all pairwise cosines = squared norm of mean unit vector.
    norm = tl.sqrt(tl.sum(x * x, 1))
    avg = tl.sum(x / tl.maximum(norm[:, None], 1.0e-12), 0) / count
    tl.store(Sim + h * G + block, tl.sum(avg * avg, 0))


def pool(x, block, *, center=False, similarity=False):
    _, s, h, d = x.shape
    g = (s + block - 1) // block
    out = torch.empty((h, g, d), device=x.device, dtype=x.dtype)
    if not similarity:
        # Subtracting one global K mean shifts a score row by a constant.
        return fused_pool(x, g, block, out), None
    mean = x.mean(1, dtype=torch.float32) if center else None
    sim = torch.empty((h, g), dtype=torch.float32, device=x.device)
    _mean_sim[(g, h)](
        x, mean, out, sim, s, h, x.stride(1), x.stride(2), center, g, block
    )
    return out, sim


def score(q_mean, k_mean):
    # Softmax and the positive attention scale do not change the top-k order.
    return torch.bmm(q_mean, k_mean.transpose(1, 2), out_dtype=torch.float32)


@triton.jit
def _select(
    Scores,
    Qsim,
    Ksim,
    Index,
    Counts,
    NQ,
    NK,
    K,
    Prefix,
    Threshold,
    CAP,
    HAS_SIM: tl.constexpr,
    BLOCK: tl.constexpr,
    HEAD_K=None,
):
    row = tl.program_id(0)
    if HEAD_K is not None:
        # One budget per local head. All query blocks share the budget,
        # but their selected keys are still input-dependent.
        K = tl.load(HEAD_K + row // NQ)
    col = tl.arange(0, BLOCK)
    real = col < NK
    s = tl.load(Scores + row * NK + col, real, other=-float("inf"))
    if HAS_SIM:
        weak = tl.load(Ksim + (row // NQ) * NK + col, real, other=0.0) <= Threshold
        s = tl.where(weak, -float("inf"), s)
    # Monotone unsigned encoding. Search the kth-largest FP32 value exactly,
    # then resolve equal scores by increasing key index.
    bits = tl.where(s == 0.0, 0.0, s).to(tl.uint32, bitcast=True)
    key = tl.where((bits >> 31) != 0, ~bits, bits ^ 0x80000000).to(tl.uint32)
    cutoff = tl.full((), 0, tl.uint32)
    for shift in range(32):
        trial = (cutoff | (tl.full((), 0x80000000, tl.uint32) >> shift)).to(tl.uint32)
        n = tl.sum(((key >= trial) & real).to(tl.int32), 0)
        cutoff = tl.where(n >= K, trial, cutoff).to(tl.uint32)
    above = real & (key > cutoff)
    equal = real & (key == cutoff)
    ties = K - tl.sum(above.to(tl.int32), 0)
    keep = above | (equal & (tl.cumsum(equal.to(tl.int32), 0) <= ties))
    keep = keep | (col < Prefix)
    if HAS_SIM:
        keep = keep | weak | (tl.load(Qsim + row) <= Threshold)
    keep = keep & real
    pos = tl.cumsum(keep.to(tl.int32), 0) - 1
    tl.store(Index + row * CAP + pos, col, mask=keep)
    if Counts is not None:
        tl.store(Counts + row, tl.sum(keep.to(tl.int32), 0))


@lru_cache(maxsize=2048)
def _head_counts(counts, device):
    # Static policy, uploaded once per distinct layer/step on this device.
    return torch.tensor(counts, dtype=torch.int32, device=device)


def select(
    scores,
    k,
    *,
    prefix=0,
    q_sim=None,
    k_sim=None,
    threshold=-0.1,
    head_blocks=(),
    head_capacity=0,
):
    h, nq, nk = scores.shape
    if not (1 <= k <= nk and 0 <= prefix <= nk):
        raise ValueError("Block count or protected prefix outside the key sequence")
    if (q_sim is None) != (k_sim is None):
        raise ValueError("Both Q and K similarities are required")
    head_k = None
    if head_capacity and not head_blocks:
        raise ValueError("A head capacity requires head budgets")
    if head_blocks:
        if len(head_blocks) != h or min(head_blocks) < 1 or max(head_blocks) > nk:
            raise ValueError("Expected one valid block count per local head")
        if q_sim is not None or prefix:
            raise ValueError("Per-head counts require unprotected Top-k")
        k = head_capacity or max(head_blocks)
        if not max(head_blocks) <= k <= nk:
            raise ValueError(
                "Head table width cannot truncate selected keys or exceed NK"
            )
        head_k = _head_counts(tuple(head_blocks), scores.device)
    cap = nk if q_sim is not None else min(nk, k + prefix)
    idx = torch.empty((1, h, nq, cap), device=scores.device, dtype=torch.int32)
    counts = None
    if prefix or q_sim is not None or head_blocks:
        counts = torch.empty((1, h, nq), device=scores.device, dtype=torch.int32)
    _select[(h * nq,)](
        scores,
        q_sim,
        k_sim,
        idx,
        counts,
        nq,
        nk,
        k,
        prefix,
        threshold,
        cap,
        q_sim is not None,
        triton.next_power_of_2(nk),
        head_k,
    )
    return BlockPlan(idx, cap, counts)


def route(
    q, k, keep, *, prefix_tokens=0, threshold=-0.1, head_blocks=(), head_capacity=0
):
    if q.shape != k.shape or q.shape[0] != 1 or q.shape[-1] != 128:
        raise ValueError("MeanSim requires matching [1,S,H,128] tensors")
    if q.stride(-1) != 1 or k.stride(-1) != 1:
        raise ValueError("Last dimension of Q/K must be contiguous")
    q_avg, qs = pool(q, 64, similarity=threshold >= 0)
    k_avg, ks = pool(k, 64, center=True, similarity=threshold >= 0)
    scores = score(q_avg, k_avg)
    return select(
        scores,
        max(1, math.floor(keep * scores.shape[-1])),
        prefix=math.ceil(prefix_tokens / 64),
        q_sim=qs,
        k_sim=ks,
        threshold=threshold,
        head_blocks=head_blocks,
        head_capacity=head_capacity,
    )
