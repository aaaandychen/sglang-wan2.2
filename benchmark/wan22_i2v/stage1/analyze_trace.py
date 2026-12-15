# SPDX-License-Identifier: Apache-2.0
"""Measure post-Ulysses self-attention spans and pair NCCL arrivals across four GPUs."""

import argparse
import sqlite3
from collections import Counter
from pathlib import Path
from statistics import mean

from results import write


def analyze(root, request=None):
    with sqlite3.connect(
        (root / "trace.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        ((start, end),) = db.execute(
            """SELECT n.start,n.end FROM NVTX_EVENTS n
         LEFT JOIN StringIds s ON s.id=n.textId
         WHERE coalesce(n.text,s.value) LIKE ? AND n.end>n.start""",
            (request or "wan_request/%",),
        ).fetchall()
        events = [[] for _ in range(4)]
        names = dict(db.execute("select id,value from StringIds"))
        ranges = {
            tid: (t, u)
            for tid, t, u in db.execute(
                """SELECT n.globalTid,n.start,n.end
         FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
         WHERE coalesce(n.text,s.value)='stage_denoising_stage'
         AND n.start>=? AND n.end<=?""",
                (start, end),
            )
        }
        assert len(ranges) == 4
        active = {
            (tid & ~0xFFFFFF, cid)
            for tid, t, cid in db.execute(
                "SELECT globalTid,start,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE start>=? AND start<?",
                (start, end),
            )
            if tid in ranges and ranges[tid][0] <= t < ranges[tid][1]
        }
        for gpu, t, u, k, pid, cid in db.execute(
            """select deviceId,start,end,shortName,globalPid,correlationId from CUPTI_ACTIVITY_KIND_KERNEL
                where start>=? and end<=? order by start""",
            (start, end),
        ):
            if (pid, cid) not in active:
                continue
            events[gpu].append(((t - start) * 1.0e-6, (u - start) * 1.0e-6, names[k]))
    return analyze_events(events)


def analyze_events(events):
    comm = [
        [i for i, e in enumerate(log) if e[2].startswith("ncclDevKernel_SendRecv")]
        for log in events
    ]
    assert all(len(idx) == 320 for idx in comm), list(map(len, comm))
    rows = []
    totals = [Counter() for _ in range(4)]
    for block in range(160):
        early = {}
        durations = {}
        for which, offset in (("qkv", 0), ("o", 1)):
            kernels = [log[idx[block * 2 + offset]] for log, idx in zip(events, comm)]
            last = max(t for t, _, _ in kernels)
            assert min(u for _, u, _ in kernels) > last
            early[which] = [last - t for t, _, _ in kernels]
            durations[which] = [u - t for t, u, _ in kernels]
        for gpu, (log, idx) in enumerate(zip(events, comm)):
            a, b = idx[2 * block : 2 * block + 2]
            payload = log[a + 1 : b]
            assert payload and not any("nccl" in n.lower() for _, _, n in payload)
            for t, u, n in payload:
                totals[gpu][n] += u - t
            rows.append(
                dict(
                    step=block // 40 + 1,
                    layer=block % 40,
                    gpu=gpu,
                    attention_gap_ms=log[b][0] - log[a][1],
                    qkv_ms=durations["qkv"][gpu],
                    o_ms=durations["o"][gpu],
                    qkv_early_ms=early["qkv"][gpu],
                    o_early_ms=early["o"][gpu],
                    select_calls=sum(n == "_select" for _, _, n in payload),
                    pool_ms=sum(u - t for t, u, n in payload if n == "_pool_kernel"),
                    select_ms=sum(u - t for t, u, n in payload if n == "_select"),
                    sage_quant_ms=sum(
                        u - t
                        for t, u, n in payload
                        if n.startswith(("_quantize_sage_", "_sage_kv_stats"))
                    ),
                    dense_core_ms=sum(
                        u - t for t, u, n in payload if "fp8_attention" in n
                    ),
                    pv_calls=sum("kernel_wan_pv_" in n for _, _, n in payload),
                    sparse_core_ms=sum(
                        u - t
                        for t, u, n in payload
                        if n.startswith(
                            (
                                "kernel_cutlass_kernel_wan_pv_",
                                "kernel_cutlass_kernel_flashinf_",
                            )
                        )
                    ),
                    kernels=len(payload),
                )
            )
    for gpu, c in enumerate(totals):
        local = [r for r in rows if r["gpu"] == gpu]
        print(
            gpu,
            "attn,QKV,O,earlyQKV,earlyO,selectors",
            *[
                round(sum(r[k] for r in local), 2)
                for k in (
                    "attention_gap_ms",
                    "qkv_ms",
                    "o_ms",
                    "qkv_early_ms",
                    "o_early_ms",
                    "select_calls",
                )
            ],
        )
        if gpu == 0:
            print([(n[:64], round(ms, 1)) for n, ms in c.most_common(12)])
    for kind in ("qkv", "o"):
        skew = [
            max(r[kind + "_early_ms"] for r in rows[i : i + 4])
            for i in range(0, len(rows), 4)
        ]
        print(
            kind,
            "start skew mean/p95 ms",
            round(mean(skew), 4),
            round(sorted(skew)[151], 4),
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    write(args.csv, analyze(args.profile))
