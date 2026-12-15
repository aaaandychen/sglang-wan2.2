# SPDX-License-Identifier: Apache-2.0
"""Compile the CuTe AOT host driver and collect counters on device 0 after a byte check."""

import argparse
import csv
import json
import os
import re
import subprocess
from pathlib import Path

from results import write

METRICS = [
    "smsp__inst_executed_pipe_tensor_subpipe_imma.sum",
    "smsp__inst_executed_pipe_tensor_subpipe_hmma.sum",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "dram__bytes_op_read.sum",
    "dram__bytes_op_write.sum",
    "lts__t_bytes.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
]


def make_driver(folder):
    # Use CuTe's typed host wrapper. Device pointers are always allocated afresh.
    info = json.loads((folder / "args.json").read_text())
    header = (folder / "wan.h").read_text()
    wrapper, signature = re.search(
        r"static inline \w+ (\w+_wan_wrapper)\(([^)]*)\)", header
    ).groups()
    types = re.findall(r"(wan_Tensor_\w+_t)\s*\*", signature)
    names = ["q", "k", "v", "out", "qs", "ks", "vs", "blocks", "blocks", "sizes"]
    gate = folder.name == "gate"
    if gate:
        names.append("blocks")
    declarations = []
    args = ["&mod"]
    for i, (typ, meta, name) in enumerate(zip(types, info["args"], names, strict=True)):
        fields = [f'buffer("{name}")']
        for k in ("sizes", "strides"):
            if meta[k]:
                fields.append("{" + ",".join(map(str, meta[k])) + "}")
        declarations.append(f"{typ} arg{i}=" + "{" + ",".join(fields) + "};")
        if i == 9:
            args.append(str(info["capacity"]))
        if i == 10:
            args.extend(["tau", "0"])
        args.append(f"&arg{i}")
    args.extend(["1.f/std::sqrt(128.f)", "nullptr"])
    assert len(args) == len(signature.split(","))
    (folder / "invoke.inc").write_text(
        "\n".join(declarations)
        + "\nauto invoke = [&]() { return "
        + wrapper
        + "("
        + ",".join(args)
        + "); };\n"
    )
    return info["rates"]


def compile_driver(folder, cuda):
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-I.",
            "-I..",
            f"-I{cuda}/include",
            str(Path(__file__).resolve().with_name("pv_replay.cpp")),
            "wan.o",
            "../libcuda_dialect_runtime_static.a",
            f"-L{cuda}/lib64",
            f"-Wl,-rpath,{cuda}/lib64",
            "-lcudart",
            "-lcuda",
            "-ldl",
            "-lpthread",
            "-o",
            "replay",
        ],
        cwd=folder,
        check=True,
    )


def sample(folder, tau):
    cmd = [str(folder / "replay"), str(tau)]
    subprocess.run(cmd, cwd=folder, check=True)
    path = folder / f"ncu-{tau}.csv"
    subprocess.run(
        [
            "ncu",
            "--launch-skip",
            "4",
            "--launch-count",
            "1",
            "--csv",
            "--page",
            "raw",
            "--print-units",
            "base",
            "--metrics",
            ",".join(METRICS),
            "--log-file",
            str(path),
            *cmd,
        ],
        cwd=folder,
        check=True,
    )
    text = path.read_text()
    if "==ERROR==" in text:
        raise RuntimeError(text[:1024])
    rows = [l for l in text.splitlines() if l.startswith('"')]
    (entry,) = csv.DictReader([rows[0], *rows[2:]])
    return dict(tau=tau, **{k: float(entry[k].replace(",", "")) for k in METRICS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cuda", type=Path, default=Path("/usr/local/cuda"))
    opts = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    root = opts.directory.resolve()
    rows = []
    for name in ("base", "gate"):
        path = root / name
        thresholds = make_driver(path)
        compile_driver(path, opts.cuda)
        for t in thresholds:
            rows.append(sample(path, t))
            print(rows[-1], flush=True)
    write(root / "pv_ncu.csv", rows)
