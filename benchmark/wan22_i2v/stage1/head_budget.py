# SPDX-License-Identifier: Apache-2.0
"""Fit head retention using only the three stage-one calibration trajectories."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

CASES = ("01", "03", "07")
POINTS = (30, 50, 70)


def read(root):
    data = defaultdict(dict)
    for rank in range(4):
        for line in (root / f"audit-{rank}.jsonl").read_text().splitlines():
            r = json.loads(line)
            case = r["case"][-2:]
            assert case in CASES and rank == r["rank"]
            slot = (r["step"], r["layer"], rank)
            assert case not in data[slot]
            data[slot][case] = r
    assert len(data) == 640 and all(len(d) == 3 for d in data.values())
    return data


def cost(row, h, p):
    # Log-linear interpolation of relative L2. Cross-validation below only
    # evaluates the measured 30/50/70 points, never extrapolated labels.
    a, b = (30, 50) if p <= 50 else (50, 70)
    x, y = (max(1e-8, row[f"volume_{i}_err"][h]) ** 2 for i in (a, b))
    return x * (y / x) ** ((p - a) / (b - a))


def allocate(rows, target, levels):
    # Ten heads on this rank. Integer capacity ensures equal work per rank.
    costs = [[mean(cost(r, h, p) for r in rows) for p in levels] for h in range(10)]
    dp = {0: (0.0, ())}
    for h in range(10):
        new = {}
        for budget, (loss, seq) in dp.items():
            for p, c in zip(levels, costs[h]):
                total = budget + p
                if (
                    total + (9 - h) * levels[0] > target * 10
                    or total + (9 - h) * levels[-1] < target * 10
                ):
                    continue
                choice = (loss + c, seq + (p,))
                if total not in new or choice < new[total]:
                    new[total] = choice
        dp = new
    return dp[10 * target][1]


def check(data):
    out = []
    for test in CASES:
        for step in range(1, 4):
            for target in (50, 44, 40, 36):
                sq, simple, mass, base = [], [], [], []
                for (i, _, _), samples in data.items():
                    if step != i:
                        continue
                    fit = [r for k, r in samples.items() if k != test]
                    ref = samples[test]
                    for h, p in enumerate(allocate(fit, target, POINTS)):
                        sq.append(cost(ref, h, p))
                        simple.append(cost(ref, h, 50))
                        mass.append(ref[f"volume_{p}_recall"][h])
                        base.append(ref["volume_50_recall"][h])
                out.append(
                    dict(
                        test=test,
                        step=step + 1,
                        keep_pct=target,
                        uniform50_rms=math.sqrt(mean(simple)),
                        head_rms=math.sqrt(mean(sq)),
                        uniform50_recall=mean(base),
                        head_recall=mean(mass),
                    )
                )
    return out


def table(data, targets):
    steps = [[]]
    for step, target in enumerate(targets, 1):
        layers = []
        for layer in range(40):
            row = []
            for rank in range(4):
                samples = data[step, layer, rank]
                percents = allocate(list(samples.values()), target, range(20, 71, 5))
                # Assign remainders deterministically to match the same
                # integer budget as ten uniform Top-k rows.
                counts = [1182 * p // 100 for p in percents]
                extra = 10 * (1182 * target // 100) - sum(counts)
                order = sorted(
                    range(10),
                    key=lambda h: (1182 * percents[h]) % 100,
                    reverse=extra > 0,
                )
                for h in order[: abs(extra)]:
                    counts[h] += 1 if extra > 0 else -1
                assert sum(counts) == 10 * (1182 * target // 100)
                row.extend(counts)
            layers.append(row)
        steps.append(layers)
    return dict(
        wan_tile="volume",
        wan_tile_start_step=1,
        step_keep=[1] + [x / 100 for x in targets],
        head_blocks=steps,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(".local/results/stage1/study01"))
    p.add_argument("--out", type=Path, default=Path("reports/stage1/head_cv.csv"))
    p.add_argument("--export", type=Path)
    p.add_argument("--percent", nargs=3, type=int)
    p.add_argument(
        "--variable-width",
        action="store_true",
        help="Control with per-layer table strides",
    )
    args = p.parse_args()
    data = read(args.root)
    if args.export:
        if not args.percent or not all(x in range(20, 71) for x in args.percent):
            p.error("provide three percentages in [20,70]")
        cfg = table(data, args.percent)
        if not args.variable_width:
            cfg["head_capacity"] = max(
                max(layer) for step in cfg["head_blocks"] for layer in step
            )
        args.export.write_text(json.dumps(cfg, separators=(",", ":")) + "\n")
        raise SystemExit
    rows = check(data)
    with args.out.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for pct in (50, 44, 40, 36):
        sub = [r for r in rows if r["keep_pct"] == pct]
        print(
            pct,
            *[round(mean(x[k] for x in sub), 5) for k in list(sub[0])[3:]],
            "lower RMS in",
            sum(x["head_rms"] < x["uniform50_rms"] for x in sub),
            "/9",
        )
