"""Repack 260412 into Diffusers names and BF16. No changes to source checkpoints."""

import ast, json, os, hashlib
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

torch.set_num_threads(8)
base = Path("/models/Wan2.2-I2V-A14B-Diffusers")
rules = Path("/sgl-workspace/sglang/python/sglang/multimodal_gen/tools/wan_repack.py")
table = next(
    ast.literal_eval(n.value)
    for n in ast.parse(rules.read_text()).body
    if isinstance(n, ast.Assign)
    and getattr(n.targets[0], "id", None) == "TRANSFORMER_KEYS_RENAME_DICT"
)


def rename(k):
    for a, b in table.items():
        k = k.replace(a, b)
    return k


for expert, comp in [("high", "transformer"), ("low", "transformer_2")]:
    src = Path(
        "/distill/wan2.2_i2v_A14b_"
        + expert
        + "_noise_lightx2v_4step_720p_260412.safetensors"
    )
    out = Path("/exp/weights") / comp
    out.mkdir(parents=True, exist_ok=True)
    expected = {}
    for p in sorted((base / comp).glob("*.safetensors")):
        with safe_open(p, framework="pt") as f:
            for k in f.keys():
                expected[k] = (p.name, f.get_slice(k).get_shape())
    index = json.loads(
        (base / comp / "diffusion_pytorch_model.safetensors.index.json").read_text()
    )
    with safe_open(src, framework="pt") as f:
        lookup = {rename(k): k for k in f.keys()}
        assert (
            len(lookup) == len(f.keys())
            and lookup.keys() == expected.keys() == index["weight_map"].keys()
        ), (set(lookup) - set(expected), set(expected) - set(lookup))
        assert all(
            f.get_slice(lookup[k]).get_shape() == shape
            and name == index["weight_map"][k]
            for k, (name, shape) in expected.items()
        )
        print(expert, len(lookup), "names + shapes verified", flush=True)
        total = 0
        for name in sorted(set(index["weight_map"].values())):
            dst = out / name
            shard = {}
            for k, (sh, shape) in expected.items():
                if sh == name:
                    src_tensor = f.get_tensor(lookup[k])
                    assert src_tensor.dtype == torch.float32
                    shard[k] = src_tensor.bfloat16().contiguous()
                    total += shard[k].numel() * 2
            if not dst.exists():
                save_file(shard, str(dst) + ".part", metadata={"format": "pt"})
                os.replace(str(dst) + ".part", dst)
            with safe_open(dst, framework="pt") as saved:
                assert set(saved.keys()) == shard.keys()
                for k, x in shard.items():
                    assert torch.equal(x, saved.get_tensor(k)), k
            print(expert, name, flush=True)
            del shard
        index["metadata"] = {"total_size": total}
        (out / "diffusion_pytorch_model.safetensors.index.json").write_text(
            json.dumps(index)
        )
        (out / "config.json").write_bytes((base / comp / "config.json").read_bytes())
        print(expert, "verified bytes", total, flush=True)
