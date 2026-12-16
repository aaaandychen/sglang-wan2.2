# SPDX-License-Identifier: Apache-2.0
"""Opt-in MeanSim routing on SM120 with dense FP8 rollback by step and layer."""

from __future__ import annotations

import math

import msgspec
import torch
from sglang.multimodal_gen.runtime.layers.attention.backends import sparge_sm120_router
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionBackend,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.fp8_fa_sm120_attn import (
    FP8FlashAttentionSM120Impl,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn import (
    _cached_block_sizes,
    _dit_layer_index,
    _load_sm120_sage_ops,
    _sm120_sage_fp8_sparse_attention,
)
from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


class SpargeSM120Backend(AttentionBackend):
    @staticmethod
    def get_supported_head_sizes():
        return [128]

    @staticmethod
    def get_enum():
        return AttentionBackendEnum.SPARGE_SM120

    @classmethod
    def supports_packed_varlen(cls) -> bool:
        return False

    @staticmethod
    def get_impl_cls():
        return SpargeSM120Impl


class MeanSimSchedule(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    # A 1.0 budget dispatches to the same FP8 dense operator as the baseline.
    # Read by WanTransformer3DModel once, before sequence sharding.
    wan_tile: str = "raster"
    wan_tile_start_step: int = 0
    keep: float = 0.5
    step_keep: tuple[float, ...] = ()
    dense_layers: tuple[int, ...] = ()
    prefix_tokens: int = 0
    sim_threshold: float = -0.1
    # Gap in base-2 logits. None keeps the upstream SM120 kernel untouched.
    pv_threshold: float | None = None

    # One row per denoising step. Empty rows inherit the step defaults.
    # Optional absolute K64 budgets [step][layer][global head] for the calibrated
    # four-way Wan layout. An empty step keeps its scalar schedule.
    head_blocks: tuple[tuple[tuple[int, ...], ...], ...] = ()
    # A shared row stride avoids compiling FlashInfer for each layer's max K.
    # Zero uses the local maximum, useful as a variable-stride control.
    head_capacity: int = 0
    layer_keep: tuple[tuple[float, ...], ...] = ()
    layer_pv_threshold: tuple[tuple[float | None, ...], ...] = ()

    def __post_init__(self):
        tables = (self.layer_keep, self.layer_pv_threshold, self.head_blocks)
        steps = {len(t) for t in (*tables, self.step_keep) if t}
        widths = {len(row) for t in tables for row in t if row}
        if len(steps) > 1 or len(widths) > 1:
            raise ValueError(
                "Expected matching step and layer counts for scheduling tables"
            )
        if self.head_capacity and (
            not self.head_blocks or not 1 <= self.head_capacity <= 1182
        ):
            raise ValueError(
                "head_capacity requires head budgets and at most 1182 keys"
            )
        if self.head_blocks:
            if self.prefix_tokens or self.sim_threshold >= 0:
                raise ValueError(
                    "Head budgets cannot use similarity or prefix overrides"
                )
            for step, layers in enumerate(self.head_blocks):
                for layer, heads in enumerate(layers):
                    keep = self.budget(step, layer)
                    if (
                        keep == 1
                        or len(heads) != 40
                        or not all(
                            1 <= k <= (self.head_capacity or 1182) for k in heads
                        )
                    ):
                        raise ValueError(
                            "Expected 40 valid head budgets for every sparse layer"
                        )
                    if any(
                        sum(heads[i : i + 10]) != int(1182 * keep) * 10
                        for i in range(0, 40, 10)
                    ):
                        raise ValueError(
                            "Each Ulysses rank must match the requested block budget"
                        )
        if any(not (0 < x <= 1) for row in self.layer_keep for x in row):
            raise ValueError("layer_keep must be in (0,1]")
        if any(
            x is not None and (not math.isfinite(x) or x <= 0)
            for row in self.layer_pv_threshold
            for x in row
        ):
            raise ValueError("layer_pv_threshold must be null or finite and positive")
        if self.pv_threshold is not None and (
            not math.isfinite(self.pv_threshold) or self.pv_threshold <= 0
        ):
            raise ValueError("pv_threshold must be finite and positive")
        if self.wan_tile_start_step < 0:
            raise ValueError("wan_tile_start_step must be nonnegative")
        if self.wan_tile not in ("raster", "spatial", "volume"):
            raise ValueError("Invalid Wan token layout")
        if self.wan_tile != "raster" and self.prefix_tokens:
            raise ValueError("Tile layout cannot be combined with prefix protection")
        if not all(0 < p <= 1 for p in (self.keep, *self.step_keep)):
            raise ValueError("keep fractions must lie in (0,1]")
        if self.prefix_tokens < 0 or any(i < 0 for i in self.dense_layers):
            raise ValueError("Layer and token indices must be non-negative")
        if not -1 <= self.sim_threshold <= 1:
            raise ValueError("sim_threshold must be in [-1,1]")

    @staticmethod
    def _row(table, step, layer):
        if not table:
            return ()
        if not 0 <= step < len(table):
            raise ValueError("Missing schedule for current denoising step")
        row = table[step]
        if row and not 0 <= layer < len(row):
            raise ValueError("Missing schedule for current transformer layer")
        return row

    def threshold(self, step: int, layer: int) -> float | None:
        row = self._row(self.layer_pv_threshold, step, layer)
        return row[layer] if row else self.pv_threshold

    def budget(self, step: int, layer: int) -> float:
        if layer in self.dense_layers:
            return 1.0
        row = self._row(self.layer_keep, step, layer)
        if row:
            return row[layer]
        if self.step_keep:
            if not 0 <= step < len(self.step_keep):
                raise ValueError("Provide one step_keep fraction per denoising step")
            return self.step_keep[step]
        return self.keep


def _pv_kernel():
    try:
        from wan_pv_sm120.api import pv_attention
    except ModuleNotFoundError as exc:
        if exc.name not in {"wan_pv_sm120", "wan_pv_sm120.api"}:
            raise
        raise RuntimeError(
            "pv_threshold requires the optional FlashInfer extension. "
            "Run benchmark/wan22_i2v/stage1/build_pv.py and add its output root to PYTHONPATH."
        ) from exc
    return pv_attention


class SpargeSM120Impl(FP8FlashAttentionSM120Impl):
    def __init__(self, *, prefix: str, **kwargs):
        from sglang.multimodal_gen.runtime.server_args import get_global_server_args

        super().__init__(prefix=prefix, **kwargs)
        self.layer = _dit_layer_index(prefix)
        if self.layer is None or self.causal or self.head_size != 128:
            raise ValueError(
                f"Expected non-causal DiT self-attention D=128, got {prefix}"
            )
        self.schedule = msgspec.convert(
            dict(get_global_server_args().attention_backend_config or {}),
            type=MeanSimSchedule,
        )

        if (
            self.schedule.head_blocks
            and get_global_server_args().enable_breakable_cuda_graph
        ):
            raise ValueError("Per-step Wan head budgets require eager execution")

        if self.schedule.pv_threshold is not None or any(
            x is not None for row in self.schedule.layer_pv_threshold for x in row
        ):
            _pv_kernel()

    def _run_pv(self, query, key, value, plan, *, threshold, counts=None):
        quantize, _ = _load_sm120_sage_ops()
        qkv = (x.transpose(1, 2).contiguous() for x in (query, key, value))
        out = _pv_kernel()(
            *quantize(*qkv),
            plan.index,
            plan.capacity,
            block_sizes=_cached_block_sizes(key.shape[1], key.device),
            q2k_block_nums=plan.counts,
            softmax_scale=self.softmax_scale,
            pv_threshold=threshold,
            pv_prefix=math.ceil(self.schedule.prefix_tokens / 64),
            pv_counts=counts,
        )
        return out.transpose(1, 2).contiguous()

    def try_lowbit_ulysses(self, q, k, v, group):
        """Return None before any collective when this layer needs the BF16 path."""
        step = get_forward_context().current_timestep
        cfg = self.schedule
        keep = cfg.budget(step, self.layer)
        if keep == 1.0 or cfg.threshold(step, self.layer) is not None:
            return None
        budgets = cfg._row(cfg.head_blocks, step, self.layer)
        if not budgets:
            return None

        from sglang.multimodal_gen.runtime.layers.attention.backends.sparge_sm120_exchange import (
            Exchange,
            pipelined,
        )

        start = 10 * torch.distributed.get_rank(group)
        job = Exchange(
            inputs=(q, k, v),
            group=group,
            keep=keep,
            counts=budgets[self.layer][start : start + 10],
            cap=cfg.head_capacity,
            scale=self.softmax_scale,
        )
        result = pipelined(job)
        logger.info_once("Wan SM120 low-bit Ulysses active on sparse steps")
        return result

    def forward(self, query, key, value, attn_metadata, *, head_offset=None):
        if (
            query.ndim != 4
            or query.shape[0] != 1
            or any(
                x.shape != query.shape or x.dtype != torch.bfloat16
                for x in (query, key, value)
            )
        ):
            raise ValueError("sparge_sm120 expects BF16 self-attention [1,S,H,128]")
        step = get_forward_context().current_timestep
        keep = self.schedule.budget(step, self.layer)
        if head_offset is not None:
            width = query.shape[2]
            if width not in (1, 2, 5) or head_offset not in range(0, 10, width):
                raise ValueError("Expected aligned Ulysses groups of 1, 2 or 5 heads")
            if keep == 1.0:
                # Dense FP8 needs adjacent heads. The sparse pool reads strides.
                query, key, value = (x.contiguous() for x in (query, key, value))
            logger.info_once(
                f"MeanSim SM120 Ulysses pipeline active: {10 // width} groups of {width} heads"
            )
        if keep == 1.0:
            return self._run(query[0], key[0], value[0]).unsqueeze(0)
        head_blocks = ()
        if self.schedule.head_blocks:
            from sglang.multimodal_gen.runtime.distributed.parallel_state import (
                get_ulysses_parallel_rank,
                get_ulysses_parallel_world_size,
            )

            layers = self.schedule._row(self.schedule.head_blocks, step, self.layer)
            if layers:
                if (
                    query.shape[1] != 75600
                    or (head_offset is None and query.shape[2] != 10)
                    or get_ulysses_parallel_world_size() != 4
                ):
                    raise ValueError(
                        "Wan head budgets require 75,600 tokens and Ulysses 4"
                    )
                start = 10 * get_ulysses_parallel_rank() + (head_offset or 0)
                head_blocks = layers[self.layer][start : start + query.shape[2]]
        plan = sparge_sm120_router.route(
            query,
            key,
            keep,
            prefix_tokens=self.schedule.prefix_tokens,
            threshold=self.schedule.sim_threshold,
            head_blocks=head_blocks,
            head_capacity=self.schedule.head_capacity if head_blocks else 0,
        )
        threshold = self.schedule.threshold(step, self.layer)
        if threshold is not None:
            logger.info_once("MeanSim SM120 warp PV pruning active")
            return self._run_pv(query, key, value, plan, threshold=threshold)
        out = _sm120_sage_fp8_sparse_attention(
            query,
            key,
            value,
            plan.index,
            plan.capacity,
            self.softmax_scale,
            plan.counts,
        )
        logger.info_once(
            f"MeanSim SM120 Q64/K64 active: S={query.shape[1]} H={query.shape[2]}"
        )
        return out
