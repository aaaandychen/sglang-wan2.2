# SPDX-License-Identifier: Apache-2.0
"""Instrument only the untimed check. Track expert storage and actual GEMM calls."""

import hashlib
import json
import os
from pathlib import Path


def install():
    import torch
    from sglang.multimodal_gen.runtime.layers.quantization.fp8 import Fp8LinearMethod
    from sglang.multimodal_gen.runtime.layers.quantization.modelopt_quant import (
        ModelOptFp4LinearMethod,
    )
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        get_forward_context,
    )
    from sglang.multimodal_gen.runtime.models.dits.wanvideo import WanTransformer3DModel

    forward = WanTransformer3DModel.forward
    fp8_expert = {"transformer": 0, "transformer_2": 1, "": None}[
        os.environ.get("WAN_CHECK_FP8", "")
    ]
    offload_fp8 = fp8_expert is not None and os.getenv("WAN_CHECK_OFFLOAD_FP8") == "1"
    if os.getenv("WAN_MIXED_DELAY_HIGH") == "1":
        if not offload_fp8 or fp8_expert != 0:
            raise ValueError("Delay probe requires high-noise FP8 component offload")
        from dataclasses import replace

        from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
            DenoisingStage,
        )

        uses = DenoisingStage.component_uses

        def delay_high(stage, *args, **kwargs):
            items = uses(stage, *args, **kwargs)
            if not any(u.component_name == "transformer" for u in items):
                raise RuntimeError("No high-noise component to defer")
            return [
                replace(u, allow_prefetch=False)
                if u.component_name == "transformer"
                else u
                for u in items
            ]

        DenoisingStage.component_uses = delay_high
        print("Probe: disabled transformer prefetch before high-noise DiT", flush=True)

    seen = {}
    counts = []

    def instrument(method_cls):
        apply = method_cls.apply

        def counted(method, layer, *args, **kwargs):
            counts.append(id(layer))
            return apply(method, layer, *args, **kwargs)

        method_cls.apply = counted

    def record(step, rank, tag, tensor):
        # CPU hashing adds synchronization, so this is a diagnostic run only.
        value = tensor.detach().cpu().contiguous()
        data = value.view(torch.uint8).numpy()
        item = dict(
            step=step,
            rank=rank,
            tag=tag,
            shape=list(value.shape),
            dtype=str(value.dtype),
            sha256=hashlib.sha256(data).hexdigest(),
        )
        with (Path(os.environ["WAN_OBSERVE"]) / f"signals-{rank}.jsonl").open("a") as f:
            print(json.dumps(item), file=f)

    def observe(model, *args, **kwargs):
        step = int(get_forward_context().current_timestep)
        expert = step // 2
        rank = torch.distributed.get_rank()
        if model.layerwise_offload_managers:
            raise RuntimeError("Unexpected DiT offload manager")
        fp8 = expert == fp8_expert
        method = Fp8LinearMethod if fp8 else ModelOptFp4LinearMethod
        dtype = torch.float8_e4m3fn if fp8 else torch.uint8
        modules = [
            m
            for m in model.blocks.modules()
            if isinstance(getattr(m, "quant_method", None), method)
        ]
        if len(modules) != 400 or not all(m.weight.dtype == dtype for m in modules):
            raise RuntimeError(
                f"Expected 400 {method.__name__} linears of dtype {dtype}, found {len(modules)}"
            )
        # Keep only addresses and a weak reference; do not extend tensor lifetimes.
        import weakref

        # Component offload may move the FP8 weights between forwards.
        # Audit its active forward and the persistent NVFP4 weights separately.
        if expert not in seen or (fp8 and offload_fp8):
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
        trace = os.getenv("WAN_MIXED_SIGNALS") == "1"
        if trace:
            hidden = kwargs.get("hidden_states") if not args else args[0]
            text = kwargs.get("encoder_hidden_states") if len(args) < 2 else args[1]
            assert hidden.shape[1] == 36, hidden.shape
            if step == 0:
                record(step, rank, "text", text if torch.is_tensor(text) else text[0])
                record(step, rank, "image", hidden[:, 16:])
            record(step, rank, "latent", hidden[:, :16])
        result = forward(model, *args, **kwargs)
        if trace:
            record(step, rank, "velocity", result)
        sizes = audit()
        if fp8 and offload_fp8:
            del seen[expert]
        observed = set(counts).intersection(id(m) for m in modules)
        if len(observed) < 320:
            raise RuntimeError(f"Only {len(observed)} distinct {method.__name__} calls")

        row = dict(
            step=step,
            rank=rank,
            expert=expert,
            precision="fp8" if fp8 else "nvfp4",
            active_linears=len(observed),
            linears=len(modules),
            calls=len(counts),
            fp8_component_offload=offload_fp8,
            delayed_high=os.getenv("WAN_MIXED_DELAY_HIGH") == "1",
            resident_bytes=sizes,
            mem_MB=torch.cuda.memory_allocated() / 2**20,
        )
        with (Path(os.environ["WAN_OBSERVE"]) / f"resident-{rank}.jsonl").open(
            "a"
        ) as f:
            print(json.dumps(row), file=f)
        return result

    instrument(ModelOptFp4LinearMethod)
    if fp8_expert is not None:
        instrument(Fp8LinearMethod)
    WanTransformer3DModel.forward = observe


if __name__ == "__mp_main__":
    install()
if __name__ == "__main__":
    from bench import main

    main(expected_self_backend="sparge_sm120")
