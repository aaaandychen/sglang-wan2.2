# SPDX-License-Identifier: Apache-2.0
"""Compare calibrated schedules and held-out video results. No CUDA imports."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from results import lines, timed_requests, write

METRICS = ("psnr_db", "ssim_y", "lpips", "first_lpips", "motion_delta", "latent_mse")


def measurements(root, run, references):
    data = list(timed_requests(root / run))
    study = (root / run / "matrix.json").exists()
    for name, ref in references.items():
        items = lines(root / ref / "video.jsonl")
        scores = {row["name"]: row for row in items}
        assert len(scores) == len(items) == (len(data) if study else 10)
        for row in data:
            key = row["request"]
            if not study:
                assert row["same_mp4_as_reference"], key
                key = f"{int(key[:2]) % 10:02d}-{row['sample']}"
            q = scores[key]
            assert (q["case"], q["sha256"], q["variant"]) == (
                row["sample"],
                row["sha256"],
                row["variant"],
            )
            row.update({name + "_" + k: q[k] for k in METRICS})
    return data


def budgets(matrix):
    for key, cfg in {v["name"]: v["settings"] for v in matrix[1:]}.items():
        assert cfg["wan_tile"] == "volume" and cfg["wan_tile_start_step"] == 1
        for step in (1, 2, 3):
            keep = (
                cfg.get("layer_keep", [[]] * 4)[step] or [cfg["step_keep"][step]] * 40
            )
            tau = (
                cfg.get("layer_pv_threshold", [[]] * 4)[step]
                or [cfg["pv_threshold"]] * 40
            )
            assert len(keep) == len(tau) == 40
            assert abs(mean(keep) - cfg["step_keep"][step]) < 1.0e-6
            for i, k in enumerate(keep):
                yield dict(
                    variant=key,
                    step=step + 1,
                    expert="high" if step == 1 else "low",
                    layer=i,
                    keep=k,
                    k_blocks=int(1182 * k),
                    pv_threshold=tau[i],
                )


def summary(data):
    for v in dict.fromkeys(row["variant"] for row in data):
        trials = [r for r in data if r["variant"] == v]
        for split in ("all", "held_out"):
            rows = [r for r in trials if split == "all" or r["split"] == split]
            if rows:
                print(
                    v,
                    split,
                    len(rows),
                    *(
                        round(mean(x[k] for x in rows), 6)
                        for k in [
                            "wall_s",
                            "denoise_s",
                            "loop_max_ms",
                            *("dense_" + m for m in METRICS),
                        ]
                    ),
                    "median wall",
                    round(median(r["wall_s"] for r in rows), 4),
                    "max wall",
                    round(max(r["wall_s"] for r in rows), 4),
                )


def hardware(root, out, double):
    jobs = ["pvbench3", "hw_mem1", "hw_occ1", "hw_v1", "hw_early1"]
    profiles = ["pvaot3", "aot_hw_v1", "aot_hw_occ1"]
    if double:
        jobs.append(double)
        profiles.append(double)
    layer = []
    for job in jobs:
        for r in lines(root / job / "pv.jsonl"):
            if r["file"] == "step2-layer20.pt" and r["pv"] in (0, 6, 2, 100000):
                layer.append(dict(run=job, **r))
    write(out / "hardware_layer.csv", layer)
    counters = []
    for label in profiles:
        with (root / label / "pv_ncu.csv").open() as f:
            for r in csv.DictReader(f):
                if r["tau"] == "0":
                    continue
                raw = (root / label / "gate" / f"ncu-{r['tau']}.csv").read_text()
                clean = [x for x in raw.splitlines() if x.startswith('"')]
                (entry,) = csv.DictReader([clean[0], *clean[2:]])
                keys = (
                    "registers_per_thread",
                    "shared_mem_per_block_dynamic",
                    "occupancy_limit_registers",
                    "occupancy_limit_shared_mem",
                )
                counters.append(
                    dict(run=label, **{k: entry["launch__" + k] for k in keys}, **r)
                )
    write(out / "hardware_ncu.csv", counters)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(".local/results/stage1"))
    p.add_argument("--out", type=Path, default=Path("reports/stage1"))
    p.add_argument("--study", nargs=2, default=("adapt1", "adaptq1"))
    p.add_argument("--formal", nargs=3, metavar=("RUN", "DENSE_REF", "TILE_REF"))
    p.add_argument(
        "--double", help="Optional double-buffer kernel job with host ncu counters"
    )
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    hardware(args.root, args.out, args.double)
    study, quality = args.study
    matrix = json.loads((args.root / study / "matrix.json").read_text())
    write(args.out / "adaptive_policy.csv", budgets(matrix))
    calibration = measurements(args.root, study, {"dense": quality})
    summary(calibration)
    write(args.out / "adaptive_calibration.csv", calibration)
    if args.formal:
        run, dense, tile = args.formal
        trials = measurements(args.root, run, {"dense": dense, "tile": tile})
        assert len(trials) == 20 and len({x["sample"] for x in trials}) == 10
        summary(trials)
        write(args.out / "adaptive_formal.csv", trials)
