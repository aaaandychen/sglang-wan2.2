# SPDX-License-Identifier: Apache-2.0
"""Verify outputs against the formal passes and summarize within-case AB/BA timings."""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from adaptive_results import METRICS, measurements, summary
from results import lines, timed_requests, write


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def quality(root, out, formal):
    for run in (formal, formal + "q"):
        assert (root / run / "exit").read_text().strip() == "0"
    data = measurements(root, formal, {"dense": formal + "q"})
    original = {
        r["case"]: r for r in read(out / "quality.csv") if r["run"] == "volume01"
    }
    new = {r["sample"]: r for r in data}
    assert len(original) == len(new) == 10
    for r in read(out / "headbudget01.csv"):
        if r["variant"] == "headshift":
            assert new[r["sample"]]["sha256"] == r["sha256"]
    write(out / (formal + ".csv"), data)
    summary(data)
    by_case = []
    for key, row in new.items():
        point = dict(sample=key, split=row["split"])
        for m in METRICS:
            point["volume45_" + m] = float(original[key][m])
            point["head_" + m] = row["dense_" + m]
            point["delta_" + m] = point["head_" + m] - point["volume45_" + m]
        by_case.append(point)
    write(out / (formal + "_quality.csv"), by_case)
    for split in ("all", "held_out"):
        sub = [r for r in by_case if split == "all" or r["split"] == split]
        for m in METRICS:
            print(
                split,
                m,
                *[
                    round(mean(r[p + m] for r in sub), 7)
                    for p in ("volume45_", "head_")
                ],
            )
    return {("volume45", k): v["sha256"] for k, v in original.items()} | {
        ("headfixed", k): v["sha256"] for k, v in new.items()
    }


def compare(path, out, hashes):
    assert (path / "exit").read_text().strip() == "0"
    # bench.py already excludes the first (headfixed) warmup.
    warm_base, warm_step, *rows = timed_requests(path)
    assert (warm_base["variant"], warm_step["variant"]) == ("volume45", "step_only")
    assert len(rows) == 60
    timeline = lines(path / "times.jsonl")
    for row in rows:
        request = timeline[int(row["request"][:2])]
        assert request["name"] == row["request"]
        snap = request["stage_metrics"]["memory_snapshots"]["after_forward"]
        row["peak_allocated_mb"] = snap["peak_allocated_mb"]
        row["peak_reserved_mb"] = snap["peak_reserved_mb"]
    pairs = []
    steps = {}
    for i in range(0, 60, 3):
        group = rows[i : i + 3]
        names = [r["variant"] for r in group]
        sample = group[0]["sample"]
        assert all(r["sample"] == sample for r in group)
        if i >= 30:
            assert [r["variant"] for r in rows[i - 30 : i - 27]] == names[::-1]
            assert rows[i - 30]["sample"] == sample
        by_name = {r["variant"]: r for r in group}
        base, head, step = (by_name[k] for k in ("volume45", "headfixed", "step_only"))
        for r in (base, head):
            assert r["sha256"] == hashes[r["variant"], sample], r["request"]
        assert steps.setdefault(sample, step["sha256"]) == step["sha256"]
        pair = dict(
            sample=sample,
            split=head["split"],
            repeat=i // 30 + 1,
            order="/".join(names),
        )
        for key in (
            "wall_s",
            "denoise_s",
            "loop_max_ms",
            "peak_mb",
            *(k for k in head if k.endswith("_rank0_ms")),
        ):
            pair["base_" + key] = base[key]
            pair["step_" + key] = step[key]
            pair["head_" + key] = head[key]
            pair["saved_" + key] = base[key] - head[key]
        pairs.append(pair)
    # Measure perceived error once per independent case. Timing trials
    # reproduce the very same MP4, so their metrics are not independent.
    qfolder = path.with_name(path.name + "q")
    assert (qfolder / "exit").read_text().strip() == "0"
    scores = {r["name"]: r for r in lines(qfolder / "video.jsonl")}
    metrics = []
    for r in rows:
        q = scores[r["request"]]
        assert q["sha256"] == r["sha256"] and q["variant"] == r["variant"]
        if len(metrics) < 30:
            metrics.append(
                dict(
                    sample=r["sample"],
                    split=r["split"],
                    variant=r["variant"],
                    **{k: q[k] for k in METRICS if k != "latent_mse"},
                )
            )
    write(out / (path.name + "_quality.csv"), metrics)
    for split in ("all", "held_out"):
        for name in ("volume45", "step_only", "headfixed"):
            subset = [
                r
                for r in metrics
                if r["variant"] == name and (split == "all" or split == r["split"])
            ]
            print(
                split,
                name,
                *[
                    round(mean(r[m] for r in subset), 6)
                    for m in METRICS
                    if m != "latent_mse"
                ],
            )
    write(out / (path.name + ".csv"), rows)
    write(out / (path.name + "_pairs.csv"), pairs)
    for key in ("wall_s", "denoise_s", "peak_mb"):
        for group in ("base_", "step_", "head_"):
            xs = [r[group + key] for r in pairs]
            print(
                key,
                group,
                "mean/median/worst",
                *[round(x, 5) for x in (mean(xs), median(xs), max(xs))],
            )
        saved = defaultdict(list)
        for r in pairs:
            saved[r["sample"]].append(r["saved_" + key])
        assert len(saved) == 10 and all(len(v) == 2 for v in saved.values())
        # Sample cases, keeping their two trials together.
        rng = random.Random(42)
        delta = list(map(mean, saved.values()))
        draws = sorted(mean(rng.choices(delta, k=10)) for _ in range(10000))
        print(
            "saved mean, case bootstrap 95%, wins",
            round(mean(delta), 5),
            round(draws[250], 5),
            round(draws[9749], 5),
            sum(r["saved_" + key] > 0 for r in pairs),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("formal")
    p.add_argument("pairs", nargs="?")
    p.add_argument("--root", type=Path, default=Path(".local/results/stage1"))
    p.add_argument("--out", type=Path, default=Path("reports/stage1"))
    args = p.parse_args()
    hashes = quality(args.root, args.out, args.formal)
    if args.pairs:
        compare(args.root / args.pairs, args.out, hashes)
