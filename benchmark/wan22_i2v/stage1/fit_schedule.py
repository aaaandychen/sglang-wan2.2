# SPDX-License-Identifier: Apache-2.0
"""Fit a fixed per-layer schedule from calibration-only Q/K/V errors."""

import argparse
import csv
import json
import math
from pathlib import Path


def allocate(rows, target):
    # Interpolate local relative L2 in log space between the three measured points.
    # Minimize summed squared error with a fixed token-block budget per step.
    def cost(row, p):
        a, b = (30, 50) if p <= 50 else (50, 70)
        x, y = (max(1.0e-9, float(row[f"volume_{k}_err"])) for k in (a, b))
        return math.exp(2 * ((b - p) * math.log(x) + (p - a) * math.log(y)) / (b - a))

    dp = {0: (0.0, [])}
    for row in rows:
        new = {}
        for p in range(30, 71, 5):
            loss = cost(row, p)
            for budget, (err, plan) in dp.items():
                key = budget + p
                if key not in new or err + loss < new[key][0]:
                    new[key] = (err + loss, plan + [p / 100])
        dp = new
    return dp[target * len(rows)][1]


def schedule(rows, mode, target):
    out = dict(
        wan_tile="volume",
        wan_tile_start_step=1,
        step_keep=[1] + [target / 100] * 3,
        pv_threshold=6.0,
    )
    if mode == "uniform":
        return out
    keep = [[]]
    threshold = [[]]
    for step in (2, 3, 4):
        layers = sorted(
            (r for r in rows if int(r["step"]) == step), key=lambda r: int(r["layer"])
        )
        assert [int(r["layer"]) for r in layers] == list(range(40))
        allocation = allocate(layers, target)
        keep.append(allocation)
        # A proxy, not a measured PV sensitivity. Compare to fixed tau at identical QK.
        order = sorted(
            range(40), key=lambda i: float(layers[i]["volume_50_err"]), reverse=True
        )
        tau = [6.0] * 40
        for rank, i in enumerate(order):
            tau[i] = 8.0 if rank < 8 else (5.0 if rank >= 24 else 6.0)
        threshold.append(tau)
    out["layer_keep"] = keep
    if mode == "joint":
        out["layer_pv_threshold"] = threshold
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--layers", type=Path, default=Path("reports/stage1/layers.csv"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with args.layers.open() as f:
        rows = list(csv.DictReader(f))
    variants = {}
    for name, mode, budget in (
        ("pv_tile45", "uniform", 45),
        ("pv_qk45", "qk", 45),
        ("pv_joint45", "joint", 45),
        ("pv_joint40", "joint", 40),
    ):
        cfg = variants[name] = schedule(rows, mode, budget)
        (args.out / f"{name}.json").write_text(json.dumps(cfg) + "\n")
    jobs = [dict(name="prime", settings=variants["pv_joint45"], case="i2v-07")]
    names = list(variants)
    for j, case in enumerate(["i2v-07", "i2v-03", "i2v-01"]):
        for name in names[j:] + names[:j]:
            jobs.append(dict(name=name, settings=variants[name], case=case))
    (args.out / "pv_adaptive.json").write_text(
        "[\n" + ",\n".join(json.dumps(j) for j in jobs) + "\n]\n"
    )
