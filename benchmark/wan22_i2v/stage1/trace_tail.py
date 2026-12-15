# SPDX-License-Identifier: Apache-2.0
"""Attribute the interval between the last CUDA event sync and stage exit per worker."""

import argparse
import sqlite3
from pathlib import Path

from results import write


def tails(path):
    db = sqlite3.connect(
        (path / "trace.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    try:
        # Global thread ids are stable only within one capture. Never sum over workers.
        events = list(
            db.execute("""SELECT n.start,n.end,n.globalTid,coalesce(n.text,s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
            WHERE n.end>n.start AND (coalesce(n.text,s.value) LIKE 'wan_request/%'
            OR coalesce(n.text,s.value)='stage_denoising_stage') ORDER BY n.start""")
        )
        for t, u, _, name in events:
            if not name.startswith("wan_request/"):
                continue
            stages = [
                (i, j, tid)
                for i, j, tid, label in events
                if label == "stage_denoising_stage" and t <= i < j <= u
            ]
            assert len(stages) == 4
            for i, j, tid in stages:
                (sync,) = db.execute(
                    """SELECT max(r.end) FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                    JOIN StringIds s ON s.id=r.nameId WHERE globalTid=? AND r.start>=? AND r.end<=?
                    AND s.value LIKE 'cudaEventSynchronize%'""",
                    (tid, i, j),
                ).fetchone()
                if sync is None:
                    raise ValueError("Expected --step-trace and CUDA runtime tracing")
                n, total, longest = db.execute(
                    """SELECT count(*),sum(r.end-r.start),max(r.end-r.start)
                    FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
                    WHERE globalTid=? AND r.start>=? AND r.end<=? AND s.value LIKE 'cudaFree_v%'""",
                    (tid, sync, j),
                ).fetchone()
                yield dict(
                    run=path.name,
                    request=name.split("/", 1)[1],
                    global_tid=tid,
                    stage_ms=(j - i) / 1e6,
                    tail_ms=(j - sync) / 1e6,
                    free_calls=n,
                    free_ms=(total or 0) / 1e6,
                    max_free_ms=(longest or 0) / 1e6,
                )
    finally:
        db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("profiles", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("reports/stage1/trace_tail.csv"))
    args = p.parse_args()
    rows = [r for path in args.profiles for r in tails(path)]
    if not rows:
        p.error("No measured requests")
    write(args.out, rows)
