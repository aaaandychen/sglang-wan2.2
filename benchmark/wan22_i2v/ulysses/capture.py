# SPDX-License-Identifier: Apache-2.0
"""Untimed capture of one real post-Ulysses attention per expert step and rank."""

import os
from pathlib import Path


def install_capture():
    import torch
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_ulysses_parallel_rank,
    )
    from sglang.multimodal_gen.runtime.layers.attention.backends.sparge_sm120_attn import (
        SpargeSM120Impl,
    )
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        get_forward_context,
    )

    original = SpargeSM120Impl.forward
    written = set()

    def capture(self, query, key, value, attn_metadata):
        if self.layer != 20:
            return original(self, query, key, value, attn_metadata)
        step = int(get_forward_context().current_timestep)
        rank = get_ulysses_parallel_rank()
        out = original(self, query, key, value, attn_metadata)
        if step not in written:
            data = (query, key, value, out)
            assert all(
                x.shape == (1, 75600, 10, 128) and x.dtype == torch.bfloat16
                for x in data
            )
            dest = Path(os.environ["WAN_USP_CAPTURE"]) / f"step{step}-rank{rank}.pt"
            torch.save(
                dict(
                    rank=rank,
                    step=step,
                    layer=20,
                    scale=self.softmax_scale,
                    qkvo=[x.contiguous().cpu() for x in data],
                ),
                dest,
            )
            written.add(step)
        return out

    SpargeSM120Impl.forward = capture


if __name__ in ("__main__", "__mp_main__"):
    install_capture()
if __name__ == "__main__":
    from bench import main

    main(expected_self_backend="sparge_sm120")
