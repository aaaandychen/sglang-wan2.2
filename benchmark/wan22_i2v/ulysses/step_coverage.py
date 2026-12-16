# SPDX-License-Identifier: Apache-2.0
"""Per-rank kernel coverage for the timed Wan request, without summing streams."""

import argparse
import re
from pathlib import Path

from profile_report import MS, merged_ns
from ulysses.summarize import save
from trace_diagnosis import load


def coverage(root):
    db, start, end, _, gpus = load(root)
    windows = db.execute(
        """SELECT globalTid, start, end, text FROM NVTX_EVENTS
           WHERE start>=? AND end<=? AND text LIKE 'denoising_step_%'
           ORDER BY start""",
        (start, end),
    ).fetchall()
    db.close()
    rows = {}
    for tid, a, b, label in windows:
        step = int(re.match(r"denoising_step_(\d+)_", label)[1]) + 1
        for gpu, launches in gpus.items():
            # Attribute by launch time on the host, not by the GPU clock
            # inside NVTX. Backlogged work can finish past the NVTX end.
            comm, other = [], []
            for x, y, name, thread, t in launches:
                if thread == tid and a <= t < b:
                    (comm if "nccl" in name.lower() else other).append((x, y))
            if not comm and not other:
                continue
            assert comm and other and (step, gpu) not in rows
            spans = comm + other
            span = max(y for _, y in spans) - min(x for x, _ in spans)
            busy = merged_ns(spans)
            nccl_only = busy - merged_ns(other)
            rows[step, gpu] = dict(
                run=root.name,
                step=step,
                gpu=gpu,
                kernel_span_ms=span / MS,
                no_kernel_ms=(span - busy) / MS,
                nccl_only_ms=nccl_only / MS,
                nccl_overlap_ms=(merged_ns(comm) - nccl_only) / MS,
                non_nccl_ms=merged_ns(other) / MS,
            )
    expected = {(step, gpu) for step in range(1, 5) for gpu in range(4)}
    if rows.keys() != expected:
        raise ValueError(f"Unexpected step/rank coverage: {rows.keys() ^ expected}")
    return [rows[key] for key in sorted(rows)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    save(args.csv, coverage(args.trace))
