# SPDX-License-Identifier: Apache-2.0
"""Export machine-readable evidence. No GPU libraries needed on the host."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import mean, median


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write(path, rows):
    rows = list(rows)
    assert rows, path
    with path.open("w", newline="") as f:
        columns = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {k: round(x, 8) if isinstance(x, float) else x for k, x in r.items()}
            )


def audit(path):
    data = [r for i in range(4) for r in lines(path / f"audit-{i}.jsonl")]
    assert len(data) == 3 * 4 * 40 * 4
    for step in range(4):
        for layer in range(40):
            rows = [r for r in data if r["step"] == step and r["layer"] == layer]
            assert len({(r["case"], r["rank"]) for r in rows}) == 12
            # First use includes Triton JIT. One record per rank is excluded only for timing.
            timed = [
                r
                for r in rows
                if not (r["case"].startswith("01-") and step == 0 and layer == 0)
            ]
            yield dict(
                step=step + 1,
                expert="high" if step < 2 else "low",
                layer=layer,
                dense_ms=median(r["dense_ms"] for r in timed),
                sparse_ms=median(r["sparse_ms"] for r in timed),
                keep=rows[0]["keep"],
                **{
                    k: mean(mean(r[k]) for r in rows)
                    for k, v in rows[0].items()
                    if isinstance(v, list)
                },
            )


def timed_requests(path):
    data = lines(path / "times.jsonl")
    traces = [lines(path / f"steps-rank{i}.jsonl") for i in range(4)]
    assert all(len(t) == len(data) for t in traces)
    matrix_file = path / "matrix.json"
    matrix = json.loads(matrix_file.read_text()) if matrix_file.exists() else None
    if matrix:
        assert len(data) == len(matrix)
    else:
        assert len(data) == 30 and sum(r["warmup"] for r in data) == 10
    ref = {}
    log = (path / "log").read_text()
    durations = re.findall(r"\[DenoisingStage\] finished in ([0-9.]+) seconds", log)
    assert len(durations) == len(data), (len(durations), len(data))
    for i, r in enumerate(data):
        case = r["name"].split("-", 1)[1]
        sha = hashlib.sha256((path / (r["name"] + ".mp4")).read_bytes()).hexdigest()
        if r["warmup"]:
            ref[case] = sha
            continue
        ts = [t[i] for t in traces]
        assert all(
            t["request_id"] == r["stage_metrics"]["request_id"]
            and t["experts"] == ["high", "high", "low", "low"]
            for t in ts
        )
        yield dict(
            run=path.name,
            variant=matrix[i]["name"] if matrix else path.name,
            sample=case,
            split="calibration"
            if case in ("i2v-01", "i2v-03", "i2v-07")
            else "held_out",
            request=r["name"],
            wall_s=r["wall"],
            denoise_s=float(durations[i]),
            loop0_ms=ts[0]["loop_ms"],
            loop_max_ms=max(t["loop_ms"] for t in ts),
            **{
                f"{e}_{j + 1}_rank0_ms": ts[0]["ms"][j]
                for j, e in enumerate(ts[0]["experts"])
            },
            peak_mb=r["peak_mb"],
            same_mp4_as_reference=(sha == ref[case]) if not matrix else None,
            sha256=sha,
        )


def near_dense(path):
    data = lines(path / "near.jsonl")
    for step in range(4):
        rows = [r for r in data if r["step"] == step]
        base = {r["rep"]: r["ms"] for r in rows if r["pct"] == 0}
        for pct in sorted(set(r["pct"] for r in rows)):
            sample = [r for r in rows if r["pct"] == pct]
            assert len(sample) == len(base) == 11
            yield dict(
                step=step + 1,
                requested_pct=pct,
                method="meansim" if pct else "fp8_fa_sm120",
                keep=(1182 * pct // 100) / 1182 if pct else 1,
                median_ms=median(r["ms"] for r in sample),
                wins=sum(r["ms"] < base[r["rep"]] for r in sample),
                delta_ms=median(r["ms"] - base[r["rep"]] for r in sample),
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(".local/results/stage1"))
    parser.add_argument("--out", type=Path, default=Path("reports/stage1"))
    parser.add_argument("--calibration", nargs="+", default=["coverage01"])
    parser.add_argument("--formal", nargs="*", default=[])
    parser.add_argument("--quality", nargs="*", default=[])
    args = parser.parse_args()
    root, out = args.root, args.out
    out.mkdir(exist_ok=True, parents=True)
    write(out / "layers.csv", audit(root / "study01"))
    write(out / "single.csv", lines(root / "layer01/layers.jsonl"))
    if (root / "edge01/near.jsonl").exists():
        write(out / "near_dense.csv", near_dense(root / "edge01"))
    if (root / "variable01/variable.jsonl").exists():
        write(out / "variable.csv", lines(root / "variable01/variable.jsonl"))
    if (root / "verify01/permutation.jsonl").exists():
        write(out / "permutation.csv", lines(root / "verify01/permutation.jsonl"))
    for name, dirs in (("calibration", args.calibration), ("requests", args.formal)):
        if not dirs:
            continue
        records = [r for path in dirs for r in timed_requests(root / path)]
        write(out / (name + ".csv"), records)
        for label in dict.fromkeys(r["variant"] for r in records):
            t = [r for r in records if r["variant"] == label]
            print(
                label,
                len(t),
                "denoise/e2e",
                *(
                    round(f(r[k] for r in t), 3)
                    for k in ("denoise_s", "wall_s")
                    for f in (mean, max)
                ),
                "identical MP4",
                sum(r["same_mp4_as_reference"] is True for r in t),
            )
    if args.quality:
        measures = [
            r for path in args.quality for r in lines(root / path / "video.jsonl")
        ]
        write(out / "quality.csv", measures)
        for label in dict.fromkeys(r["variant"] for r in measures):
            q = [r for r in measures if r["variant"] == label]
            print(
                label,
                len(q),
                "latent/PSNR/SSIM/LPIPS",
                *(
                    round(mean(r[k] for r in q), 5)
                    for k in ("latent_mse", "psnr_db", "ssim_y", "lpips")
                ),
            )


if __name__ == "__main__":
    main()
