# SPDX-License-Identifier: Apache-2.0
"""Measure slow-rank skew and the room for a two-way Ulysses overlap."""

import argparse
import sqlite3
from collections import defaultdict
from pathlib import Path

from analyze_trace import analyze
from results import write


def summarize(trace, out):
    rows = analyze(trace)
    report = []
    for gpu in range(4):
        for step in range(1, 5):
            layer_rows = [r for r in rows if r["gpu"] == gpu and r["step"] == step]
            assert len(layer_rows) == 40
            total = dict.fromkeys(("qkv", "o", "skew", "compute", "overlap"), 0.0)
            for row in layer_rows:
                iq = row["qkv_ms"] - row["qkv_early_ms"]
                oo = row["o_ms"] - row["o_early_ms"]
                comp = row["attention_gap_ms"]
                # Idealized 2x5. Input 1 overlaps compute 0, then output
                # 0 overlaps compute 1. Every duration scales linearly in
                # the head count. No extra launches, copies or contention.
                total["qkv"] += iq
                total["o"] += oo
                total["compute"] += comp
                total["skew"] += row["qkv_early_ms"] + row["o_early_ms"]
                total["overlap"] += (min(iq, comp) + min(oo, comp)) / 2
            report.append(
                dict(
                    gpu=gpu,
                    step=step,
                    qkv_after_last_arrival_ms=total["qkv"],
                    o_after_last_arrival_ms=total["o"],
                    earlier_arrival_ms=total["skew"],
                    attention_interval_ms=total["compute"],
                    modeled_overlap_ms=total["overlap"],
                )
            )
    out.parent.mkdir(exist_ok=True, parents=True)
    write(out, report)


def profile_spans(trace, out, whole=False):
    """Union CUDA intervals within one warmed denoise or each isolated replay."""
    from profile_report import MS, merged_ns

    db = sqlite3.connect(
        (trace / "trace.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    query = """SELECT n.globalTid, n.start, n.end, coalesce(n.text,s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
            WHERE coalesce(n.text,s.value) LIKE ? ORDER BY n.start"""
    if whole:
        ((_, start, end, _),) = db.execute(query, ("wan_request/%",)).fetchall()
        ranges = [
            row
            for row in db.execute(query, ("stage_denoising_stage",))
            if start <= row[1] < row[2] <= end
        ]
        assert len(ranges) == 4
    else:
        ranges = db.execute(query, ("usp/%/step%/turn%",)).fetchall()
    # The denoise NVTX interval covers CPU launches only. Enqueued work can
    # finish long after range exit, especially the final attention layers.
    launches = {}
    if whole:
        api = db.execute(
            """SELECT globalTid,start,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME
                         WHERE start>=? AND start<?""",
            (start, end),
        )
        bounds = {tid: (a, b) for tid, a, b, _ in ranges}
        for tid, t, cid in api:
            if tid in bounds and bounds[tid][0] <= t < bounds[tid][1]:
                launches[tid & ~0xFFFFFF, cid] = tid
    kernels = defaultdict(list)
    for (
        pid,
        g,
        a,
        b,
        name,
        cid,
    ) in db.execute("""SELECT k.globalPid,k.deviceId,k.start,k.end,s.value,k.correlationId
          FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName ORDER BY k.start"""):
        kernels[pid].append((g, a, b, name, cid))
    db.close()
    rows = []
    devices = defaultdict(set)
    for tid, start, end, label in ranges:
        if whole:
            meta = dict(run=trace.name)
        else:
            _, variant, step, turn = label.split("/")
            meta = dict(step=int(step[4:]) + 1, turn=int(turn[4:]), variant=variant)
        comm, other, core = [], [], []
        gpus = set()
        for gpu, a, b, name, cid in kernels[tid & ~0xFFFFFF]:
            if whole:
                if launches.get((tid & ~0xFFFFFF, cid)) != tid:
                    continue
            elif a < start or b > end:
                continue
            gpus.add(gpu)
            (comm if "nccl" in name.lower() else other).append((a, b))
            if "fp8_attention_sm120" in name or "flash_fwd_sm120_sage" in name:
                core.append((a, b))
        if len(gpus) != 1 or not comm or not core:
            raise ValueError(f"Incomplete GPU trace for {label}, pid {tid >> 24}")
        gpu = gpus.pop()
        devices[label].add(gpu)
        nccl = merged_ns(comm)
        rows.append(
            dict(
                **meta,
                nccl_calls=len(comm),
                attention_calls=len(core),
                gpu=gpu,
                launch_range_ms=(end - start) / MS,
                nccl_ms=nccl / MS,
                core_ms=merged_ns(core) / MS,
                overlap_non_nccl_ms=(nccl + merged_ns(other) - merged_ns(comm + other))
                / MS,
                overlap_core_ms=(nccl + merged_ns(core) - merged_ns(comm + core)) / MS,
            )
        )
    assert rows and all(len(r) == 4 for r in devices.values())
    out.parent.mkdir(exist_ok=True, parents=True)
    write(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--whole", action="store_true")
    args = parser.parse_args()
    if args.replay or args.whole:
        profile_spans(args.trace, args.output, args.whole)
    else:
        summarize(args.trace, args.output)
