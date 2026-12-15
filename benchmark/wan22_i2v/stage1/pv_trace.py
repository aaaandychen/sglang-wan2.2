# SPDX-License-Identifier: Apache-2.0
"""Report register pressure and four-rank attention spans from two nsys captures."""

import argparse
import sqlite3
from pathlib import Path
from statistics import median

from analyze_trace import analyze
from results import write


def kernel_rows(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("""SELECT n.text,k.start,k.end,k.registersPerThread,
        k.staticSharedMemory + k.dynamicSharedMemory,k.blockX*k.blockY*k.blockZ,k.localMemoryPerThread
        FROM NVTX_EVENTS n JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON n.globalTid=r.globalTid
        AND r.start>=n.start AND r.end<=n.end JOIN CUPTI_ACTIVITY_KIND_KERNEL k
        ON k.correlationId=r.correlationId AND (r.globalTid & ~16777215)=k.globalPid
        WHERE n.text LIKE 'pv_tau_%' ORDER BY k.start""").fetchall()
        limits = db.execute("""SELECT DISTINCT maxRegistersPerSm,maxShmemPerSm,maxWarpsPerSm,threadsPerWarp
        FROM TARGET_INFO_GPU""").fetchall()
    ((regs, smem, warps, warp_size),) = limits
    assert rows
    for label in dict.fromkeys(r[0] for r in rows):
        group = [r for r in rows if r[0] == label]
        ((reg, shared, threads, local),) = {r[3:] for r in group}
        # An upper bound ignoring allocation granularity and reserved resources.
        ctas = min(
            regs // (threads * reg), smem // shared, warps * warp_size // threads
        )
        yield dict(
            gate=label,
            count=len(group),
            median_ms=median((r[2] - r[1]) * 1e-6 for r in group),
            registers_per_thread=reg,
            shared_bytes=shared,
            local_bytes_per_thread=local,
            threads=threads,
            cta_upper_bound=ctas,
            warp_upper_bound=ctas * threads // warp_size,
            max_warps=warps,
        )


def paired_rows(path):
    import json

    matrix = json.loads((path / "matrix.json").read_text())
    for i, v in enumerate(matrix[1:], 1):
        name = f"{i:02d}-{v['case']}"
        rows = analyze(path, "wan_request/" + name)
        for r in rows:
            assert r["pv_calls"] == int(
                "pv_threshold" in v["settings"] and r["step"] > 1
            ), r
        for step in range(1, 5):
            for gpu in range(4):
                group = [r for r in rows if r["gpu"] == gpu and r["step"] == step]
                assert len(group) == 40
                yield dict(
                    request=name,
                    variant=v["name"],
                    gpu=gpu,
                    step=step,
                    expert="high" if step <= 2 else "low",
                    **{
                        k: sum(r[k] for r in group)
                        for k in group[0]
                        if k not in ("step", "layer", "gpu")
                    },
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--single", type=Path)
    p.add_argument("--paired", type=Path)
    p.add_argument("--out", type=Path, default=Path("reports/stage1"))
    p.add_argument("--paired-name", default="pv_pair.csv")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.single:
        write(args.out / "pv_kernel.csv", kernel_rows(args.single))
    if args.paired:
        write(args.out / args.paired_name, paired_rows(args.paired))
