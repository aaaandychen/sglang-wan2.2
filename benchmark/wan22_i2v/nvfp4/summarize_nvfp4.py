# SPDX-License-Identifier: Apache-2.0
"""Run with PYTHONPATH=stage1. Check residency and pair 10x2 reference trials."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean, median

from adaptive_results import METRICS, measurements
from results import lines, write


def audit(path):
    records = []
    for i in range(4):
        rows = lines(path / f"resident-{i}.jsonl")
        assert [r["step"] for r in rows] == [0, 1, 2, 3] * 3
        for j, r in enumerate(rows):
            assert r["rank"] == i and r["linears"] == 400
            mem = r.pop("resident_bytes")
            if j >= 2:
                assert set(mem) == {"0", "1"}
            records.append(
                dict(request=j // 4, **r, high_bytes=mem["0"], low_bytes=mem.get("1"))
            )
    return records


def paired_interval(rows, metric):
    """Keep both trials of each video together when resampling input cases."""
    groups = {}
    for row in rows:
        groups.setdefault(row["sample"], []).append(row[metric])
    assert len(groups) == 10 and all(len(values) == 2 for values in groups.values())
    cases = [mean(values) for values in groups.values()]
    rng = Random(42)
    draws = sorted(sum(rng.choices(cases, k=10)) / 10 for _ in range(10000))
    return draws[250], draws[9749]


def export(root, out, run):
    for folder in (run, run + "q", run + "vs8"):
        assert (root / folder / "exit").read_text().strip() == "0"
    for ref in ("dense01", "headfixed01"):
        if (root / ref / "cases.json").read_bytes() != (
            root / run / "cases.json"
        ).read_bytes():
            raise ValueError(f"Input mismatch with {ref}")
    new = measurements(root, run, {"dense": run + "q", "sparse": run + "vs8"})
    old = measurements(root, "headfixed01", {"dense": "headfixed01q"})
    assert len(old) == len(new) == 20
    data = []
    for group, rows in (("headfixed01", old), (run, new)):
        reqs = {r["name"]: r for r in lines(root / group / "times.jsonl")}
        for row in rows:
            snap = reqs[row["request"]]["stage_metrics"]["memory_snapshots"][
                "after_forward"
            ]
            data.append(
                dict(
                    **row,
                    allocated_mb=snap["peak_allocated_mb"],
                    reserved_mb=snap["peak_reserved_mb"],
                )
            )
        print(group)
        for key in (
            "wall_s",
            "denoise_s",
            "high_1_rank0_ms",
            "high_2_rank0_ms",
            "low_3_rank0_ms",
            "low_4_rank0_ms",
            "peak_mb",
        ):
            xs = [r[key] for r in rows]
            print(key, *(round(f(xs), 4) for f in (mean, median, max)))
        for split in ("all", "held_out"):
            sub = [r for r in rows[:10] if split == "all" or r["split"] == split]
            print(
                split, *[round(mean(r["dense_" + k] for r in sub), 6) for k in METRICS]
            )
    write(out / "requests.csv", data)
    paired = []
    for a, b in zip(old, new, strict=True):
        assert a["request"] == b["request"]
        paired.append(
            dict(
                request=a["request"],
                sample=a["sample"],
                split=a["split"],
                **{"saved_" + k: a[k] - b[k] for k in ("wall_s", "denoise_s")},
                **{"delta_" + k: b["dense_" + k] - a["dense_" + k] for k in METRICS},
            )
        )
    write(out / "paired.csv", paired)
    for k in ["saved_wall_s", "saved_denoise_s"]:
        print(
            k,
            mean(x[k] for x in paired),
            sum(x[k] > 0 for x in paired),
            paired_interval(paired, k),
        )
    print(
        "vs sparse",
        *[round(mean(r["sparse_" + k] for r in new[:10]), 6) for k in METRICS],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("check")
    p.add_argument("formal", nargs="?")
    p.add_argument("--root", type=Path, default=Path(".local/results/stage1"))
    p.add_argument("--out", type=Path, default=Path("reports/nvfp4"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "resident.csv", audit(args.root / args.check))
    if args.formal:
        export(args.root, args.out, args.formal)
