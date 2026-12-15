# SPDX-License-Identifier: Apache-2.0
"""Calibrated NVFP4 PTQ of the 260412 BF16 Diffusers repack, without replacing it."""

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

MAX_FP4 = 6.0
MAX_SCALE = 448.0
INDEX = "diffusion_pytorch_model.safetensors.index.json"


def activation_ranges(path):
    if (path / "exit").read_text().strip() != "0":
        raise ValueError("Incomplete calibration")
    amax = [{}, {}]
    for rank in range(4):
        samples = [
            json.loads(line)
            for line in (path / f"amax-{rank}.jsonl").read_text().splitlines()
        ]
        assert [s["step"] for s in samples] == list(range(4)) * 4
        for s in samples:
            target = amax[s["step"] // 2]
            for name, value in s["amax"].items():
                assert math.isfinite(value) and value > 0
                target[name] = max(target.get(name, 0), value)
    for expert in amax:
        assert len(expert) == 400, len(expert)
    return amax


def runtime_name(key):
    return (
        key.replace(".attn1.", ".")
        .replace(".to_out.0", ".to_out")
        .replace(".ffn.net.0.proj", ".ffn.fc_in")
        .replace(".ffn.net.2", ".ffn.fc_out")
    )


def pack(x):
    from flashinfer import fp4_quantize

    x = x.cuda()
    lo, hi = torch.aminmax(x)
    scale = torch.maximum(-lo, hi).float().reshape(1) / (MAX_FP4 * MAX_SCALE)
    bits, scales = fp4_quantize(x, 1 / scale, is_sf_swizzled_layout=False)
    n, k = x.shape
    bits = bits.view(torch.uint8).reshape(n, k // 2)
    scales = scales.view(torch.float8_e4m3fn).reshape(n, k // 16)
    # Verify the actual nibble order, scale layout and global multiplier
    # independently on rows distributed over every projection.
    lookup = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device=x.device
    )
    stride = max(n // 32, 1)
    sample = bits[::stride]
    codes = torch.stack([sample & 15, sample >> 4], -1).long()
    y = (
        lookup[codes].reshape(-1, k // 16, 16)
        * scales[::stride].float().unsqueeze(-1)
        * scale
    )
    ref = x[::stride].float()
    err = ((y.reshape_as(ref) - ref).norm() / ref.norm()).item()
    if not (0 < err < 0.18):
        raise ValueError(f"invalid packed weight relative error: {err}")
    return bits.cpu(), scales.cpu(), scale.cpu(), err


@torch.inference_mode()
def convert(source, dest, ranges):
    dest.mkdir(parents=True, exist_ok=False)
    index = json.loads((source / INDEX).read_text())["weight_map"]
    mapping = {}
    size = 0
    errors = {}
    for name in sorted(set(index.values())):
        shard = {}
        with safe_open(source / name, framework="pt", device="cpu") as f:
            for key in f.keys():
                assert index[key] == name
                w = f.get_tensor(key)
                if (
                    key.startswith("blocks.")
                    and key.endswith(".weight")
                    and w.ndim == 2
                ):
                    prefix = key.removesuffix(".weight")
                    act_max = ranges[runtime_name(prefix)]
                    assert w.dtype == torch.bfloat16
                    packed, scales, scale2, err = pack(w)
                    shard[key] = packed
                    shard[prefix + ".weight_scale"] = scales
                    shard[prefix + ".weight_scale_2"] = scale2
                    shard[prefix + ".input_scale"] = torch.tensor(
                        [act_max / (MAX_FP4 * MAX_SCALE)], dtype=torch.float32
                    )
                    errors[prefix] = err
                else:
                    shard[key] = w
            assert not (mapping.keys() & shard.keys())
            mapping.update(dict.fromkeys(shard, name))
            size += sum(t.numel() * t.element_size() for t in shard.values())
            save_file(shard, dest / name, metadata={"format": "pt"})
        print(dest.name, name, len(errors), size, flush=True)
    assert len(errors) == 400 and set(index) <= set(mapping)
    (dest / INDEX).write_text(
        json.dumps(dict(metadata=dict(total_size=size), weight_map=mapping))
    )
    (dest / "config.json").write_bytes((source / "config.json").read_bytes())
    print(
        dest.name,
        "packed bytes",
        size,
        "max sampled weight relative L2",
        max(errors.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("calibration", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(6)
    for i, (name, act) in enumerate(
        zip(("transformer", "transformer_2"), activation_ranges(args.calibration))
    ):
        with torch.cuda.device(i):
            convert(Path("/exp/weights") / name, args.dest / name, act)
