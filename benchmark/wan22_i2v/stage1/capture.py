# SPDX-License-Identifier: Apache-2.0
"""Record post-Ulysses DiT inputs once. Never active during benchmark timing."""

import os
from pathlib import Path


def install_capture():
    import torch
    import torch.distributed as dist
    from sglang.multimodal_gen.runtime.layers.attention.backends.fp8_fa_sm120_attn import (
        FP8FlashAttentionSM120Backend,
        FP8FlashAttentionSM120Impl,
    )
    from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn import (
        _dit_layer_index,
    )
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        get_forward_context,
    )

    class Capture(FP8FlashAttentionSM120Impl):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.layer = _dit_layer_index(kwargs["prefix"])

        def forward(self, query, key, value, attn_metadata):
            if self.layer == 20 and dist.get_rank() == 0:
                step = int(get_forward_context().current_timestep)
                path = Path(os.environ["WAN_CAPTURE_PATH"]) / f"step{step}-layer20.pt"
                if not path.exists():
                    tensors = (query, key, value)
                    print(
                        "CAPTURE",
                        path,
                        query.shape,
                        query.dtype,
                        query.stride(),
                        flush=True,
                    )
                    assert query.shape == (1, 75600, 10, 128)
                    torch.save(
                        dict(
                            qkv=[x.contiguous().cpu() for x in tensors],
                            strides=[x.stride() for x in tensors],
                        ),
                        path,
                    )
            return super().forward(query, key, value, attn_metadata)

    FP8FlashAttentionSM120Backend.get_impl_cls = staticmethod(lambda: Capture)


if __name__ in ("__mp_main__", "__main__"):
    install_capture()

if __name__ == "__main__":
    from bench import main

    main()
