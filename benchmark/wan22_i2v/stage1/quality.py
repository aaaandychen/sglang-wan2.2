# SPDX-License-Identifier: Apache-2.0
"""Compare decoded frames separately from timed requests. LPIPS v0.1 SqueezeNet."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def frames(p):
    cap = cv2.VideoCapture(str(p))
    try:
        for _ in range(81):
            ok, frame = cap.read()
            if not ok or frame.shape != (720, 1280, 3):
                raise ValueError(f"Incomplete video: {p}")
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if cap.read()[0]:
            raise ValueError(f"Extra frames: {p}")
    finally:
        cap.release()


def rgb(frames, device):
    return (
        torch.as_tensor(np.stack(frames), device=device).permute(0, 3, 1, 2).float()
        / 255
    )


def ssim(y, z):
    # BT.601 luminance, Gaussian window, no padding on the valid interior.
    kernel = torch.arange(-5, 6, device=y.device, dtype=torch.float32)
    kernel = torch.softmax(-0.5 * (kernel / 1.5) ** 2, dim=0)
    values = torch.cat((y, z, y * y, z * z, y * z))
    blurred = F.conv2d(
        F.conv2d(values, kernel.view(1, 1, 1, 11)), kernel.view(1, 1, 11, 1)
    )
    a, b, aa, bb, ab = blurred.chunk(5)
    return (
        ((2 * a * b + 0.01**2) * (2 * (ab - a * b) + 0.03**2))
        / ((a * a + b * b + 0.01**2) * (aa - a * a + bb - b * b + 0.03**2))
    ).mean((1, 2, 3))


def compare(a, b, ref_image, metric, device):
    original = frames(a)
    test = frames(b)
    reference = rgb(
        [cv2.cvtColor(cv2.imread(str(ref_image)), cv2.COLOR_BGR2RGB)], device
    )
    y_coef = reference.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]
    prev = None
    vals = []
    for start in range(0, 81, 6):
        n = min(6, 81 - start)
        x = rgb([next(original) for _ in range(n)], device)
        z = rgb([next(test) for _ in range(n)], device)
        if start == 0:
            f0 = float(metric(z[:1], reference, normalize=True).item())
            f0_base = float(metric(x[:1], reference, normalize=True).item())
        mse = (x - z).square().mean((1, 2, 3))
        score = ssim(
            (x * y_coef).sum(1, keepdim=True), (z * y_coef).sum(1, keepdim=True)
        )
        cost = metric(z, x, normalize=True).view(-1)
        pair = torch.stack((x, z), dim=1)
        if prev is None:
            prev = pair[:1]
        motion = torch.cat([prev, pair]).diff(dim=0).abs().mean((2, 3, 4))
        prev = pair[-1:]
        vals.append(torch.stack([mse, score, cost, motion[:, 0], motion[:, 1]], dim=1))
    if next(original, None) is not None or next(test, None) is not None:
        raise ValueError("Expected exactly 81 frames")
    data = torch.cat(vals).cpu().numpy()
    assert np.isfinite(data).all()
    return data, dict(
        psnr_db=-10 * np.log10(max(float(data[:, 0].mean()), 1.0e-12)),
        ssim_y=data[:, 1].mean(),
        lpips=data[:, 2].mean(),
        first_lpips=f0,
        base_first_lpips=f0_base,
        motion_delta=np.abs(data[1:, 3] - data[1:, 4]).mean(),
        lpips_last=data[-1, 2],
    )


def metadata(p):
    rows = list(map(json.loads, (p / "times.jsonl").read_text().splitlines()))
    if (p / "matrix.json").is_file():
        variants = json.loads((p / "matrix.json").read_text())
        for r, v in zip(rows, variants):
            r["variant"] = v["name"]
    else:
        for r in rows:
            r["variant"] = p.name
    return rows


@torch.inference_mode()
def main():
    import lpips

    args = argparse.ArgumentParser()
    args.add_argument("--baseline", type=Path, required=True)
    args.add_argument("--runs", type=Path, nargs="+", required=True)
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--device", default="cuda")
    args.add_argument(
        "--include-repeats", action="store_true",
        help="Compare timed videos too, even if only the reference round saved latents.",
    )
    opts = args.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    net = lpips.LPIPS(net="squeeze", verbose=False).eval().to(opts.device)
    refs = {
        r["name"].split("-", 1)[1]: opts.baseline / r["name"]
        for r in metadata(opts.baseline)
        if r["variant"] in ("audit", "dense", opts.baseline.name)
        and (opts.baseline / (r["name"] + ".pt")).exists()
    }
    opts.out.mkdir(parents=True, exist_ok=True)
    for run in opts.runs:
        for r in metadata(run):
            if (run / "matrix.json").exists() and (
                r["warmup"] or r["variant"] in ("audit", "dense")
            ):
                continue
            if (
                not opts.include_repeats
                and not (run / "matrix.json").exists()
                and not (run / (r["name"] + ".pt")).exists()
            ):
                continue
            case = r["name"].split("-", 1)[1]
            cur = run / r["name"]
            ref = refs[case]
            video = cur.with_suffix(".mp4")
            data, v = compare(
                ref.with_suffix(".mp4"),
                video,
                Path("/cases/images") / (case + ".png"),
                net,
                opts.device,
            )
            saved = cur.with_suffix(".pt")
            if saved.is_file() and ref.with_suffix(".pt").is_file():
                load = lambda p: torch.load(
                    p, map_location="cpu", weights_only=True
                ).float()
                x = load(ref.with_suffix(".pt"))
                y = load(saved)
                assert x.shape == y.shape and torch.isfinite(y).all()
                v["latent_mse"] = float((x - y).square().mean())
                v["latent_rel_l2"] = float((x - y).norm() / x.norm())
            rec = dict(
                run=run.name,
                name=r["name"],
                variant=r["variant"],
                case=case,
                sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                **{k: float(t) for k, t in v.items()},
            )
            print(rec, flush=True)
            with (opts.out / "video.jsonl").open("a") as f:
                print(json.dumps(rec, allow_nan=False), file=f)
            np.savetxt(
                opts.out / f"{run.name}-{cur.name}.csv",
                data,
                delimiter=",",
                header="mse_rgb_01,ssim_y,lpips,motion_ref,motion_run",
                comments="",
            )


if __name__ == "__main__":
    main()
