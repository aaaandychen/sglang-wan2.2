# SPDX-License-Identifier: Apache-2.0
"""Build a private SM120 module from a pinned FlashInfer source and a small diff."""

import argparse
import hashlib
import importlib.util
import subprocess
import tempfile
from pathlib import Path

SOURCES = {
    "kernel.py": (
        "sm120_blk64/flash_fwd_sm120_sage.py",
        "e0801d56003fd6a9cdb8a9415f82e14d5d97831185f71d8ac62caac7500b8fdb",
    ),
    "api.py": (
        "bsa_attn_sm120.py",
        "2363a45a749f118a4e8c053cd123ee99598d84f14a0d5fe0908dce09396b7906",
    ),
}


def build(root):
    source = (
        Path(importlib.util.find_spec("flashinfer").origin).parent / "cute_dsl/sparse"
    )
    patch = Path(__file__).with_name("sm120_pv.patch")
    target = root / "wan_pv_sm120"
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        scratch = Path(temp)
        for name, (rel, expected) in SOURCES.items():
            data = (source / rel).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise RuntimeError(
                    f"Unrecognized FlashInfer {rel}. Check the SM120 ABI before porting this patch."
                )
            (scratch / name).write_bytes(data)
        subprocess.run(
            ["patch", "--batch", "--fuzz=0", "-p1", "-i", str(patch.resolve())],
            cwd=scratch,
            check=True,
        )
        (scratch / "__init__.py").write_text(
            "# Private FlashInfer 0.7.4 variant for Wan PV pruning.\n"
        )
        target.mkdir(exist_ok=True)
        for name in (*SOURCES, "__init__.py"):
            f = scratch / name
            compile(f.read_bytes(), str(f), "exec")
            if (target / name).exists() and (
                target / name
            ).read_bytes() != f.read_bytes():
                raise FileExistsError(
                    f"Use a fresh build directory instead of overwriting {target / name}"
                )
        for name in (*SOURCES, "__init__.py"):
            (scratch / name).replace(target / name)
    print("Built", target, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
