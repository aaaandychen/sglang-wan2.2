"""Compare paired requests with an immutable 10-case reference. CPU only."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean

STAGES = (
    "TextEncodingStage",
    "ImageVAEEncodingStage",
    "DenoisingStage",
    "DecodingStage",
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_run(root):
    if (root / "exit").read_text().strip() != "0":
        raise ValueError(f"nonzero run status: {root}")
    stages = {}
    for line in (root / "run.log").read_text(errors="replace").splitlines():
        if line.startswith("BEGIN "):
            name = line.split()[1]
            stages[name] = {}
        match = re.search(r"\[(\w+Stage)\] finished in ([0-9.]+) seconds", line)
        if match and match[1] in STAGES:
            stages[name][match[1]] = float(match[2])
    rows = []
    for line in (root / "times.jsonl").read_text().splitlines():
        raw = json.loads(line)
        name = raw["name"]
        case = name.split("-", 1)[1]
        item = dict(
            case=case,
            name=name,
            wall=raw["wall"],
            peak=raw["peak_mb"],
            warmup=raw["warmup"],
            sha256=sha256(root / (name + ".mp4")),
        )
        item.update({key: stages[name][key] for key in STAGES})
        rows.append(item)
    return rows


def compare_frames(ref, candidate):
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    a, b = (cv2.VideoCapture(str(path)) for path in (ref, candidate))
    frame_mse, luminance_ssim = [], []

    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    try:
        for _ in range(81):
            ok_a, x = a.read()
            ok_b, y = b.read()
            assert ok_a and ok_b and x.shape == y.shape == (720, 1280, 3)
            frame_mse.append(float(np.mean((x.astype(np.float32) - y) ** 2)))
            x, y = [
                cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
                for img in (x, y)
            ]
            u, v = blur(x), blur(y)
            c1, c2 = 2.55**2, 7.65**2
            ssim = (
                (2 * u * v + c1)
                * (2 * (blur(x * y) - u * v) + c2)
                / (
                    (u * u + v * v + c1)
                    * (blur(x * x) - u * u + blur(y * y) - v * v + c2)
                )
            )
            luminance_ssim.append(float(ssim[5:-5, 5:-5].mean()))
        assert not a.read()[0] and not b.read()[0]
    finally:
        a.release()
        b.release()
    return dict(
        mse=mean(frame_mse),
        psnr_db=10 * math.log10(255**2 / mean(frame_mse)) if any(frame_mse) else None,
        ssim_y=mean(luminance_ssim),
        frame_mse=frame_mse,
        frame_ssim_y=luminance_ssim,
    )


def analyze(ref, run):
    ref_cfg = json.loads((ref / "cases.json").read_text())
    ref_cases = {c["id"]: c for c in ref_cfg}
    for case in json.loads((run / "cases.json").read_text()):
        assert ref_cases[case["id"]] == case, case["id"]
    reference = read_run(ref)
    rows = read_run(run)
    ref_latents = {
        r["case"]: ref / (r["name"] + ".pt") for r in reference if r["warmup"]
    }
    videos = {r["case"]: r for r in reference if not r["warmup"]}
    for r in rows:
        key = r["case"]
        video = videos[key]
        r["same_mp4"] = video["sha256"] == r["sha256"]
        if not r["same_mp4"] and not r["warmup"]:
            r.update(
                compare_frames(
                    ref / (video["name"] + ".mp4"), run / (r["name"] + ".mp4")
                )
            )
        latent = run / (r["name"] + ".pt")
        if latent.exists():
            import torch

            x, y = (
                torch.load(p, map_location="cpu", weights_only=True)
                for p in (ref_latents[key], latent)
            )
            assert x.shape == y.shape == (1, 16, 21, 90, 160)
            assert torch.isfinite(y).all()
            delta = x.float() - y.float()
            r.update(
                latent_equal=torch.equal(x, y),
                latent_mse=delta.square().mean().item(),
                latent_max=delta.abs().max().item(),
            )
    timed = [r for r in rows if not r["warmup"]]
    paired = [
        r
        for r in reference
        if not r["warmup"] and r["case"] in {t["case"] for t in timed}
    ]

    def stats(values):
        return {
            **{k: mean(r[k] for r in values) for k in ("wall", *STAGES)},
            "peak": max(r["peak"] for r in values),
            "worst": max(r["wall"] for r in values),
        }

    summary = dict(
        name=run.name,
        requests=len(timed),
        unique=len({r["case"] for r in timed}),
        matches=sum(r["same_mp4"] for r in timed),
        baseline=stats(paired),
        candidate=stats(timed),
    )
    summary["speedup"] = summary["baseline"]["wall"] / summary["candidate"]["wall"]
    (run / "comparison.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2)
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    args = p.parse_args()
    for root in args.runs:
        analyze(args.reference, root)
