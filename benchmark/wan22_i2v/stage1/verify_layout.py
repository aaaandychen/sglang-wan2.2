# SPDX-License-Identifier: Apache-2.0
"""Check tiled RoPE, Ulysses partition, dense invariance, then FP8 sensitivity."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from layer_bench import dense, restore
from sglang.multimodal_gen.runtime.layers.rotary_embedding import NDRotaryEmbedding
from sglang.multimodal_gen.runtime.models.dits.wan_tile import shard_rope, tile_order


def err(x, y):
    return float((x.float() - y.float()).norm() / y.float().norm())


def sampled(q, k, v, idx):
    scores = q[0, idx].transpose(0, 1).float() @ k[0].permute(1, 2, 0).float()
    return (scores * (128**-0.5)).softmax(-1) @ v[0].transpose(0, 1).float()


def bf16(xs):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return F.scaled_dot_product_attention(
            *(x.transpose(1, 2) for x in xs)
        ).transpose(1, 2)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    rotary = NDRotaryEmbedding(
        rope_dim_list=[44, 42, 42], rope_theta=10000, dtype=torch.float64
    )
    original = rotary.forward_3d_sequence_shard(75600, 0, 3600, 80, device)
    rows = torch.cat(
        [
            torch.arange(0, 75600, 945, device=device),
            torch.arange(75584, 75600, device=device),
        ]
    )
    args.out.mkdir(exist_ok=True, parents=True)
    for step in range(4):
        xs = restore(args.inputs / f"step{step}-layer20.pt")
        ref = sampled(*xs, rows)
        flash = bf16(xs)
        fp = dense(xs)
        for tile in ((1, 8, 8), (2, 4, 8)):
            perm, inv = tile_order((21, 45, 80), tile, device)
            assert torch.equal(perm[inv], torch.arange(75600, device=device))
            shards = [
                shard_rope(rotary, perm, rank, 18900, 3600, 80) for rank in range(4)
            ]
            for i, full in enumerate(original):
                assert torch.equal(torch.cat([x[i] for x in shards])[inv], full)
            tiled = [x.index_select(1, perm) for x in xs]
            sample = sampled(*tiled, inv[rows])
            torch.testing.assert_close(sample, ref, atol=1e-4, rtol=1.0e-4)
            diff = err(bf16(tiled).index_select(1, inv), flash)
            assert diff < 0.01, diff
            fp_diff = err(dense(tiled).index_select(1, inv), fp)
            rec = dict(
                step=step, tile=tile, fp32=err(sample, ref), bf16=diff, fp8=fp_diff
            )
            with (args.out / "permutation.jsonl").open("a") as f:
                print(json.dumps(rec), file=f)
            print("equiv", rec, flush=True)


if __name__ == "__main__":
    main()
