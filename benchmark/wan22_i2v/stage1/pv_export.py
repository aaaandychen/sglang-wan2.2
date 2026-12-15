# SPDX-License-Identifier: Apache-2.0
"""Export real CuTe JITs and their exact inputs for isolated host-side ncu."""

import argparse
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import torch
from flashinfer.cute_dsl.sparse import bsa_attn_sm120
from layer_bench import pack, restore, sb, sr
from wan_pv_sm120 import api


def write_tensor(path, t):
    # Tensors are contiguous in their original BHSD (V: BHDS) storage.
    assert t.is_contiguous()
    t.detach().view(torch.uint8).cpu().numpy().tofile(path)


def export_one(folder, module, fn, args, kw, rates):
    folder.mkdir()
    metadata = []
    capture = module.to_cute_tensor

    def record(x, *a, **k):
        tensor = capture(x, *a, **k)
        metadata.append(
            dict(
                sizes=[
                    int(n) for n, m in zip(x.shape, tensor.dynamic_shapes_mask) if m
                ],
                strides=[
                    int(n) for n, m in zip(x.stride(), tensor.dynamic_strides_mask) if m
                ],
            )
        )
        return tensor

    cache = {}
    with (
        patch.object(module, "to_cute_tensor", record),
        patch.object(module, "_sm120_sage_compile_cache", cache),
    ):
        for t in rates:
            metadata.clear()
            output = fn(*args, **kw, **({"pv_threshold": float(t)} if t else {}))
            assert torch.isfinite(output).all()
            write_tensor(folder / f"ref{t}.bin", output)
        (jit,) = cache.values()
        assert len(metadata) == (11 if rates[0] else 10)
        (folder / "args.json").write_text(
            json.dumps(dict(args=metadata, capacity=args[-1], rates=rates))
        )
        print(folder, type(jit), flush=True)
        jit.export_to_c(str(folder), "wan")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    opts = p.parse_args()
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        12,
        0,
    )
    q, k, v = xs = restore(opts.inputs / "step2-layer20.pt")
    plan = sr.route(q, k, 0.5)
    assert plan.counts is None
    quantize, base = sb._load_sm120_sage_ops()
    args = (*quantize(*pack(xs)), plan.index, plan.capacity)
    sizes = sb._cached_block_sizes(q.shape[1], q.device)
    kw = dict(block_sizes=sizes, softmax_scale=128**-0.5, backend="cute_dsl")
    for name, x in zip(
        ("q", "k", "v", "qs", "ks", "vs", "blocks", "sizes"),
        (*args[:-1], sizes),
        strict=True,
    ):
        write_tensor(opts.out / f"{name}.bin", x)
    import cutlass

    root = Path(cutlass.__file__).resolve().parents[2] / (
        "cu" + torch.version.cuda.split(".")[0]
    )
    for f in ["lib/libcuda_dialect_runtime_static.a", "include/CuteDSLRuntime.h"]:
        shutil.copyfile(root / f, opts.out / Path(f).name)
    export_one(opts.out / "base", bsa_attn_sm120, base, args, kw, [0])
    export_one(opts.out / "gate", api, api.pv_attention, args, kw, [50, 6, 2])


if __name__ == "__main__":
    main()
