# SPDX-License-Identifier: Apache-2.0
"""Observe actual Wan linear inputs on each rank. Never used in timed runs."""

import json
import os
from pathlib import Path


def install():
    import torch
    from sglang.multimodal_gen.runtime.layers.linear import (
        ColumnParallelLinear,
        RowParallelLinear,
    )
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        get_forward_context,
    )
    from sglang.multimodal_gen.runtime.models.dits.wanvideo import WanTransformer3DModel

    orig = WanTransformer3DModel.forward
    out = Path(os.environ["WAN_OBSERVE"])

    def observe(model, *args, **kw):
        step = int(get_forward_context().current_timestep)
        values = {}

        def capture(name):
            def hook(_module, inputs):
                lo, hi = torch.aminmax(inputs[0].detach())
                values[name] = torch.maximum(-lo, hi).float()

            return hook

        handles = [
            m.register_forward_pre_hook(capture(k))
            for k, m in model.named_modules()
            if k.startswith("blocks.")
            and isinstance(m, (ColumnParallelLinear, RowParallelLinear))
        ]
        try:
            result = orig(model, *args, **kw)
        finally:
            for handle in handles:
                handle.remove()
        rank = torch.distributed.get_rank()
        record = dict(
            step=step,
            amax=dict(zip(values, torch.stack(list(values.values())).tolist())),
        )
        with (out / f"amax-{rank}.jsonl").open("a") as f:
            print(json.dumps(record, allow_nan=False), file=f)
        print("calibrated", rank, step, len(values), flush=True)
        return result

    WanTransformer3DModel.forward = observe


if __name__ == "__mp_main__":
    install()
if __name__ == "__main__":
    from bench import main

    main(expected_self_backend="sparge_sm120")
