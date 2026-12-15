# SPDX-License-Identifier: Apache-2.0
"""Instrument only the untimed check. Track expert storage and actual GEMM calls."""

import json
import os
from pathlib import Path


def install():
    import torch
    from sglang.multimodal_gen.runtime.layers.quantization.modelopt_quant import (
        ModelOptFp4LinearMethod,
    )
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        get_forward_context,
    )
    from sglang.multimodal_gen.runtime.models.dits.wanvideo import WanTransformer3DModel

    forward = WanTransformer3DModel.forward
    apply = ModelOptFp4LinearMethod.apply
    seen = {}
    counts = []

    def counted(method, layer, *args, **kwargs):
        counts.append(id(layer))
        return apply(method, layer, *args, **kwargs)

    def observe(model, *args, **kwargs):
        step = int(get_forward_context().current_timestep)
        expert = step // 2
        rank = torch.distributed.get_rank()
        if model.layerwise_offload_managers:
            raise RuntimeError("Unexpected DiT offload manager")
        modules = [
            m
            for m in model.blocks.modules()
            if isinstance(getattr(m, "quant_method", None), ModelOptFp4LinearMethod)
        ]
        if len(modules) != 400 or not all(
            m.weight.dtype == torch.uint8 for m in modules
        ):
            raise RuntimeError(f"Expected 400 packed linears: {len(modules)}")
        # Keep only addresses and a weak reference; do not extend tensor lifetimes.
        import weakref

        if expert not in seen:
            seen[expert] = (
                weakref.ref(model),
                tuple(p.data_ptr() for p in model.parameters()),
            )

        def audit():
            sizes = {}
            for key, (ref, ptrs) in seen.items():
                net = ref()
                assert net is not None
                ps = list(net.parameters())
                assert all(p.is_cuda for p in ps)
                assert ptrs == tuple(p.data_ptr() for p in ps)
                sizes[key] = sum(p.numel() * p.element_size() for p in ps)
            return sizes

        audit()
        counts.clear()
        result = forward(model, *args, **kwargs)
        sizes = audit()
        assert len(set(counts)) >= 320, len(counts)
        row = dict(
            step=step,
            rank=rank,
            expert=expert,
            linears=len(modules),
            calls=len(counts),
            resident_bytes=sizes,
            mem_MB=torch.cuda.memory_allocated() / 2**20,
        )
        with (Path(os.environ["WAN_OBSERVE"]) / f"resident-{rank}.jsonl").open(
            "a"
        ) as f:
            print(json.dumps(row), file=f)
        return result

    ModelOptFp4LinearMethod.apply = counted
    WanTransformer3DModel.forward = observe


if __name__ == "__mp_main__":
    install()
if __name__ == "__main__":
    from bench import main

    main(expected_self_backend="sparge_sm120")
