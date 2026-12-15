# SPDX-License-Identifier: Apache-2.0
"""Summarize paired Wan PV runs. Denoising time is never summed across devices."""

import argparse
from pathlib import Path
from statistics import mean, median

from results import lines, timed_requests, write


def normalize(cases, record):
    return next(r["variant"] for r in cases if r["request"] == record["name"])


def skips(path, cases):
    for rank in range(4):
        for record in lines(path / f"pv-rank{rank}.jsonl"):
            if record["name"].startswith("00-"):
                continue
            assert rank == record["rank"]
            label = normalize(cases, record)
            calls = record["per_head_executed"]
            assert len(calls) == 120
            for index, counts in enumerate(calls):
                assert len(counts) == 10
                fractions = [1 - v / record["per_head_budget"] for v in counts]
                assert all(0 <= v <= 1 for v in fractions)
                yield dict(
                    variant=label,
                    case=record["name"].split("-", 1)[1],
                    rank=rank,
                    step=index // 40 + 2,
                    layer=index % 40,
                    skip=mean(fractions),
                    min_head_skip=min(fractions),
                    max_head_skip=max(fractions),
                )


def quality(src, items):
    for label, path in src.items():
        data = {r["name"]: r for r in lines(path / "video.jsonl")}
        for c in items:
            q = data[c["request"]]
            assert c["sha256"] == q["sha256"] and q["variant"] == c["variant"]
            for metric in (
                "psnr_db",
                "ssim_y",
                "lpips",
                "latent_mse",
                "motion_delta",
                "first_lpips",
            ):
                c[f"{label}_{metric}"] = q[metric]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(".local/results/stage1"))
    p.add_argument("--out", type=Path, default=Path("reports/stage1"))
    p.add_argument("--bench", default="pvbench3")
    p.add_argument("--study", default="pvstudy3")
    p.add_argument("--reference", default="pvquality3")
    p.add_argument("--dense", default="pvqdense3")
    p.add_argument("--formal")
    p.add_argument("--formal-reference")
    p.add_argument("--formal-dense")
    args = p.parse_args()
    root = args.root
    args.out.mkdir(exist_ok=True, parents=True)
    layer = lines(root / args.bench / "pv.jsonl")
    write(args.out / "pv_layer.csv", layer)
    cases = list(timed_requests(root / args.study))
    warp = list(skips(root / args.study, cases))
    write(args.out / "pv_warps.csv", warp)
    quality({"no_pv": root / args.reference, "dense": root / args.dense}, cases)
    write(args.out / "pv_cases.csv", cases)
    print(
        "variant, loop median (ms), stages, actual skip %, no-PV PSNR/SSIM/LPIPS/MSE, dense PSNR/LPIPS"
    )
    for label in dict.fromkeys(c["variant"] for c in cases):
        timed = [r for r in cases if r["variant"] == label]
        assert len(timed) == 3
        ratios = [r["skip"] for r in warp if r["variant"] == label]
        assert len(ratios) == (0 if label == "pv_0" else 480)
        print(
            label,
            round(median(r["loop0_ms"] for r in timed), 2),
            [round(r["loop0_ms"]) for r in timed],
            round(mean(ratios) * 100, 3) if ratios else 0,
            *(
                round(mean(r[k] for r in timed), 6)
                for k in (
                    "no_pv_psnr_db",
                    "no_pv_ssim_y",
                    "no_pv_lpips",
                    "no_pv_latent_mse",
                    "dense_psnr_db",
                    "dense_lpips",
                )
            ),
        )
    if args.formal:
        trials = list(timed_requests(root / args.formal))
        # Each measured MP4 must be identical to that case's separate reference export.
        assert all(t["same_mp4_as_reference"] for t in trials)
        for t in trials:
            t["timed_request"] = t["request"]
            t["request"] = f"{int(t['request'][:2]) % 10:02d}-{t['sample']}"
        quality(
            {"no_pv": root / args.formal_reference, "dense": root / args.formal_dense},
            trials,
        )
        write(args.out / "pv_formal.csv", trials)


if __name__ == "__main__":
    main()
