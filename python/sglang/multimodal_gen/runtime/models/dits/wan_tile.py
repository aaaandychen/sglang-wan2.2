# SPDX-License-Identifier: Apache-2.0
"""Compact Wan token permutations. No synthetic tokens enter attention or FFN."""

from functools import lru_cache

import torch


@lru_cache(maxsize=4)
def tile_order(
    shape: tuple[int, int, int], tile: tuple[int, int, int], device: torch.device
):
    """Return new-to-original indices and the inverse, keeping ragged edges in raster order."""
    dt, dh, dw = tile
    grid = torch.arange(shape[0] * shape[1] * shape[2], device="cpu").view(shape)
    t, h, w = (n // b * b for n, b in zip(shape, tile))
    blocks = grid[:t, :h, :w].reshape(t // dt, dt, h // dh, dh, w // dw, dw)
    order = blocks.permute(0, 2, 4, 1, 3, 5).reshape(-1)
    extra = torch.ones(grid.numel(), dtype=torch.bool, device="cpu")
    extra[order] = False
    perm = torch.cat([order, grid.flatten()[extra]])
    return perm.to(device), perm.argsort().to(device)


def shard_rope(rotary, perm, rank, local_len, frame_stride, width):
    # Generate the normal global table. Take exactly the same rows as patch tokens.
    cos, sin = rotary.forward_3d_sequence_shard(
        perm.numel(), 0, frame_stride, width, perm.device
    )
    indices = perm.narrow(0, rank * local_len, local_len)
    return cos.index_select(0, indices), sin.index_select(0, indices)
