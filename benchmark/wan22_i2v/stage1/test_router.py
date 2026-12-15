# SPDX-License-Identifier: Apache-2.0
"""Deterministic checks for the SM120 selector, including partially valid blocks."""

import unittest

import torch


def test_tile_order():
    from sglang.multimodal_gen.runtime.models.dits.wan_tile import tile_order

    for shape in ((21, 45, 80), (1, 3, 8), (4, 8, 16)):
        indices = torch.arange(shape[0] * shape[1] * shape[2])
        for tile in ((1, 8, 8), (2, 4, 8)):
            perm, inv = tile_order(shape, tile, torch.device("cpu"))
            assert torch.equal(perm[inv], indices)
            assert torch.equal(inv[perm], indices)
            if shape == (21, 45, 80):
                assert perm[8].item() == 80
                if tile[0] == 2:
                    assert perm[32].item() == 3600
                    assert perm[70400].item() == 44 * 80


def test_schedule():
    from sglang.multimodal_gen.runtime.layers.attention.backends.sparge_sm120_attn import (
        MeanSimSchedule,
    )

    cfg = MeanSimSchedule(step_keep=(1.0, 0.5, 0.5, 0.5))
    assert sum(cfg.budget(t, i) < 1 for t in range(4) for i in range(40)) == 120
    ends = MeanSimSchedule(step_keep=(1.0, 1.0, 0.5, 0.5), dense_layers=(0, 1, 38, 39))
    assert sum(ends.budget(t, i) < 1 for t in range(4) for i in range(40)) == 72
    per_rank = (450, 494) * 5
    schedule = MeanSimSchedule(step_keep=(1.0, 0.4), head_blocks=((), (per_rank * 4,)))
    assert schedule.budget(1, 0) == 0.4
    for kw in (
        {"keep": 0.4, "head_blocks": (((472,) * 39,),)},
        {"keep": 0.4, "head_blocks": (((473,) * 40,),)},
        {"keep": 0.4, "head_blocks": (((472,) * 40,),), "prefix_tokens": 1},
        {"keep": 0.4, "head_blocks": (((472,) * 40,),), "head_capacity": 471},
        {"head_capacity": 500},
        {"keep": 0.0},
        {"wan_tile": "volume", "prefix_tokens": 3600},
        {"step_keep": (1.0, 1.1)},
    ):
        with unittest.TestCase().assertRaises(ValueError):
            MeanSimSchedule(**kw)


@unittest.skipUnless(torch.cuda.is_available(), "Requires the CUDA selector")
def test_router():
    from sglang.multimodal_gen.runtime.layers.attention.backends.sparge_sm120_router import (
        pool,
        route,
        select,
    )

    torch.manual_seed(42)
    tied = torch.zeros((2, 5, 16), device="cuda")
    table = select(tied, 4, head_blocks=(2, 6))
    assert table.capacity == 6
    for h, n in enumerate([2, 6]):
        assert torch.all(table.counts[0, h] == n)
        assert torch.all(table.index[0, h, :, :n] == torch.arange(n, device="cuda"))
    fixed = select(tied, 4, head_blocks=(2, 6), head_capacity=10)
    assert fixed.capacity == 10
    assert torch.equal(fixed.counts, table.counts)
    for h, n in enumerate((2, 6)):
        assert torch.equal(fixed.index[:, h, :, :n], table.index[:, h, :, :n])
    for cap in (1, 5, 17):
        with unittest.TestCase().assertRaises(ValueError):
            select(tied, 4, head_blocks=(2, 6), head_capacity=cap)
    for bad in ((3,), (3, 0), (2, 17)):
        with unittest.TestCase().assertRaises(ValueError):
            select(tied, 4, head_blocks=bad)
    x = torch.randn(1, 75600, 2, 128, dtype=torch.bfloat16, device="cuda")
    for center in (False, True):
        avg, sim = pool(x, 64, center=center, similarity=True)
        z = x[0].float()
        if center:
            z = z - z.mean(0, keepdim=True)
        for j in (0, 1181):
            chunk = z[64 * j : 64 * j + 64]
            ref = torch.nn.functional.normalize(chunk, dim=-1).mean(0).square().sum(-1)
            torch.testing.assert_close(sim[:, j], ref, rtol=1.0e-4, atol=1.0e-5)
            torch.testing.assert_close(
                avg[:, j].float(), chunk.mean(0), rtol=0.01, atol=1.0e-4
            )
    for size in (16, 1182):
        for scores in (
            torch.randn(2, 82, size, device="cuda"),
            torch.zeros(2, 82, size, device="cuda"),
        ):
            k = size // 3
            top = torch.argsort(scores, descending=True, stable=True)[..., :k]
            for protect in (False, True):
                opts = {}
                prefix = min(7, k)
                if protect:
                    qs = torch.rand(2, 82, device="cuda")
                    ks = torch.rand(2, size, device="cuda")
                    opts = dict(prefix=prefix, q_sim=qs, k_sim=ks, threshold=0.125)
                    top = torch.argsort(
                        scores.masked_fill(ks[:, None] <= 0.125, -torch.inf),
                        descending=True,
                        stable=True,
                    )[..., :k]
                expected = torch.zeros_like(scores, dtype=torch.bool).scatter_(
                    2, top, True
                )
                if protect:
                    expected |= (qs[..., None] <= 0.125) | (ks[:, None] <= 0.125)
                    expected[..., :prefix] = True
                plan = select(scores, k, **opts)
                if protect:
                    torch.testing.assert_close(plan.counts[0], expected.sum(-1).int())
                else:
                    assert plan.counts is None
                mask = torch.arange(plan.capacity, device="cuda") < expected.sum(
                    -1, keepdim=True
                )
                rows = plan.index[0].masked_fill(~mask, size)
                torch.testing.assert_close(
                    rows.long(),
                    torch.arange(size, device="cuda")
                    .expand_as(scores)
                    .masked_fill(~expected, size)
                    .sort(-1)
                    .values[..., : plan.capacity],
                )
    print("selector OK", route(x, x, 0.3).index.shape)


if __name__ == "__main__":
    test_tile_order()
    test_schedule()
    test_router()
