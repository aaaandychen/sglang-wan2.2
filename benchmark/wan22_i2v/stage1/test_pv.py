# SPDX-License-Identifier: Apache-2.0
"""Targeted tests for warp decisions, denominator updates, tails and static capture."""

import importlib.util
import unittest

import torch


class ScheduleTest(unittest.TestCase):
    def test_step_layer_schedule(self):
        from sglang.multimodal_gen.runtime.layers.attention.backends.sparge_sm120_attn import (
            MeanSimSchedule,
        )

        cfg = MeanSimSchedule(
            step_keep=(1.0, 0.5),
            layer_keep=((), (0.4, 0.6)),
            layer_pv_threshold=((), (None, 8.0)),
            pv_threshold=6.0,
        )
        self.assertEqual(cfg.budget(0, 0), 1.0)
        self.assertEqual(cfg.budget(1, 0), 0.4)
        self.assertEqual(cfg.budget(1, 1), 0.6)
        self.assertIsNone(cfg.threshold(1, 0))
        self.assertEqual(cfg.threshold(1, 1), 8.0)
        self.assertEqual(cfg.threshold(0, 1), 6.0)
        for invalid in (
            dict(layer_keep=((0.0,),)),
            dict(layer_pv_threshold=((-1.0,),)),
            dict(layer_keep=((0.6,), (0.6, 0.7))),
            dict(layer_keep=((0.6,),), step_keep=(1.0, 0.6)),
        ):
            with self.assertRaises(ValueError):
                MeanSimSchedule(**invalid)
        with self.assertRaises(ValueError):
            cfg.budget(1, 2)

    def test_opt_in_only(self):
        from sglang.multimodal_gen.runtime.layers.attention.backends.sparge_sm120_attn import (
            MeanSimSchedule,
        )

        self.assertIsNone(MeanSimSchedule().pv_threshold)
        for tau in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                MeanSimSchedule(pv_threshold=tau)


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (12, 0)
    and importlib.util.find_spec("wan_pv_sm120"),
    "Build the local SM120 PV variant first",
)
class WarpTest(unittest.TestCase):
    def setUp(self):
        from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn import (
            _load_sm120_sage_ops,
        )
        from wan_pv_sm120.api import pv_attention

        self.pv = pv_attention
        self.base = _load_sm120_sage_ops()[1]
        q = torch.zeros((1, 1, 80, 128), dtype=torch.int8, device="cuda")
        q[0, 0, :16, 0] = 1
        q[0, 0, 32:48, 0] = -1
        q[0, 0, 48:63, 0] = 1
        k = torch.zeros_like(q)
        k[0, 0, 64:, 0] = 4
        # V data are constant over each 16-token interleave group.
        v = torch.ones((1, 1, 128, 128), device="cuda")
        v[..., 64:80] = 2.0
        v[..., 80:] = 3.0
        self.indices = torch.tensor(
            [[[[0, 1], [0, 1]]]], device="cuda", dtype=torch.int32
        )
        self.args = (
            q,
            k,
            v.to(torch.float8_e4m3fn),
            *(torch.ones(1, 1, n, device="cuda") for n in (4, 2, 128)),
            self.indices,
            2,
        )
        self.kw = dict(
            softmax_scale=1.0,
            block_sizes=torch.tensor([64, 16], device="cuda", dtype=torch.int32),
            backend="cute_dsl",
        )
        self.counts = torch.empty(1, 1, 2, 4, dtype=torch.int32, device="cuda")

    def run_pv(self, tau=4.0, prefix=0, nums=None):
        return self.pv(
            *self.args,
            **self.kw,
            pv_counts=self.counts,
            pv_threshold=tau,
            pv_prefix=prefix,
            q2k_block_nums=nums,
        )

    def test_warp_tail_and_prefix(self):
        ref = self.base(*self.args, **self.kw)
        out = self.run_pv()
        # The kernel visits tail block 1 before block 0. In warp 3 a
        # single zero query must keep block 0 for all 16 rows.
        self.assertEqual(self.counts[0, 0, 0].tolist(), [1, 2, 2, 2])
        self.assertEqual(self.counts[0, 0, 1, 0].item(), 2)
        self.assertTrue(torch.equal(out[..., 16:, :], ref[..., 16:, :]))
        self.assertTrue(torch.all(out[0, 0, :16] == 2.0))
        self.assertTrue(torch.equal(self.run_pv(8.0), ref))
        self.assertTrue(torch.equal(self.run_pv(prefix=1), ref))
        nums = torch.tensor([[[1, 0]]], device="cuda", dtype=torch.int32)
        partial = self.run_pv(nums=nums)
        self.assertTrue(torch.all(partial[..., :64, :] == 1.0))
        self.assertTrue(torch.all(partial[..., 64:, :] == 0.0))

    def test_replay_updates_decision(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.run_pv()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = self.run_pv()
            graph.replay()
            self.assertEqual(self.counts[0, 0, 0, 0].item(), 1)
            self.args[0].zero_()
            graph.replay()
            self.assertEqual(self.counts[0, 0, 0, 0].item(), 2)
            self.assertTrue(torch.equal(out, self.base(*self.args, **self.kw)))
        torch.cuda.current_stream().wait_stream(stream)
