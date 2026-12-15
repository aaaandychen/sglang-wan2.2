# SPDX-License-Identifier: Apache-2.0
"""Isolated head-budget experiments for Wan I2V, Ulysses 4, original stage-1 executor."""

import torch
from sglang.multimodal_gen.runtime.layers.attention.backends import (
    sparge_sm120_router as sr,
)


@torch.inference_mode()
def verify(path):
    from layer_bench import restore, run_sparse
    from sglang.multimodal_gen.runtime.models.dits.wan_tile import tile_order

    perm, _ = tile_order((21, 45, 80), (2, 4, 8), torch.device("cuda:0"))
    for i in [1, 2, 3]:
        xs = tuple(
            x.index_select(1, perm) for x in restore(path / f"step{i}-layer20.pt")
        )
        q, k, v = xs
        budgets = [236, 354, 531, 709, 827] * 2
        table = sr.route(q, k, 0.45, head_blocks=tuple(budgets), head_capacity=828)
        actual = run_sparse(xs, table)
        assert torch.isfinite(actual).all()
        for keep in sorted(set(budgets)):
            ref = sr.route(q, k, (keep + 0.1) / 1182)
            out = run_sparse(xs, ref)
            for h, n in enumerate(budgets):
                if keep == n:
                    assert torch.all(table.counts[:, h] == n)
                    assert torch.equal(table.index[:, h, :, :n], ref.index[:, h])
                    torch.testing.assert_close(
                        actual[:, :, h], out[:, :, h], atol=0, rtol=0
                    )
        print("exact indices and outputs", i + 1, flush=True)


if __name__ == "__main__":
    from pathlib import Path

    verify(Path("/exp/stage1/capture"))
