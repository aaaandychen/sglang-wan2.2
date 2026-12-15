# SPDX-License-Identifier: Apache-2.0
"""Read 4-GPU Nsight traces without summing GPU times as latency."""

import argparse
import csv
import json
import sqlite3
from pathlib import Path


def intervals(db, run, request):
    # Use the identical first QKV exchange -> last output exchange window for
    # both runs; this intentionally excludes the first prefetch before attention.
    matrix = run / "matrix.json"
    if matrix.is_file():
        entries = json.loads(matrix.read_text())
        index = next(
            i for i, x in enumerate(entries) if (x["name"], x["case"]) == request
        )
        size = len(entries)
    else:
        size = 2
        index = 1
    streams = dict(
        db.execute(
            """SELECT deviceId,streamId FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName WHERE s.value='_select' GROUP BY 1,2 HAVING COUNT(*)=?""",
            (120 * size,),
        )
    )
    assert set(streams) == set(range(4)), streams
    rows = [[] for _ in range(4)]
    for gpu, stream, t, u in db.execute(
        """SELECT deviceId,streamId,start,end FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName WHERE s.value='ncclDevKernel_SendRecv' ORDER BY start"""
    ):
        if stream == streams[gpu]:
            rows[gpu].append((t, u))
    for gpu, interval in enumerate(rows):
        assert len(interval) == 320 * size, (gpu, len(interval))
        yield gpu, interval[320 * index][0], interval[320 * (index + 1) - 1][1]


def extract(path, run, tag, request):
    db = sqlite3.connect(
        (path / "trace.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    for gpu, t, u in intervals(db, run, request):
        total, largest, ms, count = db.execute(
            """SELECT coalesce(sum(bytes),0), coalesce(max(bytes),0), coalesce(sum(end-start),0)*1e-6,count(*) FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE deviceId=? AND copyKind=1 AND end>? AND start<?""",
            (gpu, t, u),
        ).fetchone()
        kernels = list(
            db.execute(
                """SELECT s.value, count(*), sum(k.end-k.start)*1e-6 FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName WHERE k.deviceId=? AND k.start>=? AND k.start<? GROUP BY 1 ORDER BY 3 DESC""",
                (gpu, t, u),
            )
        )
        if gpu == 0:
            for name, n, dt in kernels[:13]:
                print(tag, n, round(dt, 1), name[:156])
        fp4 = [
            (n, dt)
            for name, n, dt in kernels
            if "gemm_sm120" in name and "f4E2M1" in name
        ]
        if tag == "nvfp4_resident" and not fp4:
            raise RuntimeError(f"No SM120 FP4 GEMMs on GPU {gpu}")
        yield dict(
            fp4_gemm_calls=sum(n for n, _ in fp4),
            fp4_gemm_ms=round(sum(ms for _, ms in fp4), 3),
            config=tag,
            case=request[1],
            gpu=gpu,
            span_ms=round((u - t) / 1e6, 2),
            h2d_MiB=round(total / 2**20, 4),
            largest_h2d_bytes=largest,
            h2d_ms=round(ms, 3),
            copies=count,
        )
    db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".local/results/stage1"))
    parser.add_argument("--out", type=Path, default=Path("reports/nvfp4/transfer.csv"))
    args = parser.parse_args()
    compare = ("headshift", "i2v-07")
    rows = list(
        extract(
            args.root / "headtrace01",
            args.root / "headbudget01",
            "fp8_offload",
            compare,
        )
    )
    rows += list(extract(args.profile, args.profile, "nvfp4_resident", compare))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
