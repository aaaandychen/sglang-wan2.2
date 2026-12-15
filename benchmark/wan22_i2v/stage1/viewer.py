# SPDX-License-Identifier: Apache-2.0
"""Bundle the exact 30 benchmark MP4s and a local, offline comparison page."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from statistics import mean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(".local/results/stage1"))
    parser.add_argument("--report", type=Path, default=Path("reports/stage1"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--joint",
        action="store_true",
        help="Compare the same 3D layout with and without PV",
    )
    mode.add_argument(
        "--pv", action="store_true", help="Compare against the PV run instead of Tile"
    )
    args = parser.parse_args()
    out = args.root / (
        "joint-comparison"
        if args.joint
        else "pv-comparison"
        if args.pv
        else "comparison"
    )
    media = out / "media"
    media.mkdir(exist_ok=True, parents=True)
    req = list(csv.DictReader((args.report / "requests.csv").open()))
    quality = list(csv.DictReader((args.report / "quality.csv").open()))
    cases = json.loads((args.root / "dense01/cases.json").read_text())
    third = "volume01"
    second = "volume01" if args.joint else "raster01"
    if args.pv or args.joint:
        csv_name = "adaptive_formal.csv" if args.joint else "pv_formal.csv"
        rows = list(csv.DictReader((args.report / csv_name).open()))
        assert len(rows) == 20
        (third,) = {r["variant"] for r in rows}
        req.extend(rows)
        quality.extend(
            dict(
                variant=third,
                case=r["sample"],
                sha256=r["sha256"],
                **{m: r[f"dense_{m}"] for m in ("psnr_db", "ssim_y", "lpips")},
            )
            for r in rows[:10]
        )
    data = []
    for j, case in enumerate(cases):
        key = case["id"]
        sample = {"id": key, "prompt": case["prompt"], "runs": []}
        assert case["fps"] == 16 and case["num_frames"] == 81
        for i, run in enumerate(("dense01", second, third)):
            rows = [r for r in req if r["variant"] == run and r["sample"] == key]
            assert len(rows) == 2
            src = args.root / run / f"{j:02d}-{key}.mp4"
            digest = hashlib.sha256(src.read_bytes()).hexdigest()
            assert all(r["sha256"] == digest for r in rows)
            dest = media / f"{key}-{i}.mp4"
            shutil.copyfile(src, dest)
            payload = {
                "path": str(dest.relative_to(out)),
                "sha256": digest,
                "time": round(mean(float(r["wall_s"]) for r in rows), 3),
            }
            if i:
                (q,) = [r for r in quality if r["variant"] == run and r["case"] == key]
                assert q["sha256"] == digest
                payload.update(
                    {k: round(float(q[k]), 4) for k in ("psnr_db", "ssim_y", "lpips")}
                )
            sample["runs"].append(payload)
        data.append(sample)
    template = Path(__file__).with_name("compare.html").read_text()
    if args.pv:
        template = template.replace("3D Tile · 45%", "原布局 · 50% + PV τ=6")
    if args.joint:
        template = template.replace("3D Tile · 45%", "3D Tile · 45% + PV τ=6").replace(
            "原布局 · 50%", "3D Tile · 45%"
        )
    (out / "index.html").write_text(
        template.replace("__DATA__", json.dumps(data).replace("<", r"\u003c"))
    )
    print(out / "index.html")


if __name__ == "__main__":
    main()
