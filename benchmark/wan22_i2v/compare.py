"""Check 81 decoded frames and compare the warm-up latent with a fixed reference."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compare_video(ref, video):
    a, b = (cv2.VideoCapture(str(p)) for p in (ref, video))
    error = []
    try:
        for _ in range(81):
            ok, x = a.read()
            ok2, y = b.read()
            assert ok and ok2 and x.shape == y.shape == (720, 1280, 3)
            error.append(float(np.square(x.astype(np.float32) - y).mean()))
        assert not a.read()[0] and not b.read()[0]
    finally:
        a.release()
        b.release()
    mse = float(np.mean(error))
    return dict(
        frames=len(error),
        pixel_mse=mse,
        psnr_db=float(10 * np.log10(255**2 / mse)) if mse else "infinite",
    )


def compare(ref, run):
    import statistics

    result = dict(run=run.name, videos={})
    times = [
        json.loads(line) for line in (run / "times.jsonl").read_text().splitlines()
    ]
    warm = times[0]
    sample = warm["name"].split("-", 1)[1]
    assert (
        warm["warmup"]
        and json.loads((ref / "input.json").read_text())["case"]["id"] == sample
    )
    wall = [
        v["wall"] for v in times if not v["warmup"] and v["name"].endswith("-" + sample)
    ]
    result["seconds"] = wall
    if wall:
        result["mean_seconds"] = statistics.mean(wall)
    ref_x = torch.load(ref / "latent.pt", map_location="cpu", weights_only=True)
    latent = run / (warm["name"] + ".pt")
    if latent.exists():
        x = torch.load(latent, map_location="cpu", weights_only=True)
        assert x.shape == ref_x.shape == (1, 16, 21, 90, 160)
        assert x.dtype == torch.float32 and torch.isfinite(x).all()
        result.update(
            latent_mse=(x - ref_x).square().mean().item(),
            latent_abs_max=(x - ref_x).abs().max().item(),
        )
    for v in times:
        if not v["name"].endswith("-" + sample):
            continue
        video = run / (v["name"] + ".mp4")
        result["videos"][video.name] = dict(
            sha256=digest(video), **compare_video(ref / "video.mp4", video)
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ref", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    for run in args.runs:
        output = json.dumps(compare(args.ref, run), indent=2)
        (run / "compare.json").write_text(output)
        print(output)
