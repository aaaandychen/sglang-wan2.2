# SPDX-License-Identifier: Apache-2.0
"""Validate expert dispatch and join mixed-precision probes with dense-reference scores.

Run after 'stage1/run.sh quality-all' with dense01 as the reference.
The order of reference samples can differ, so match by dataset ID.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def check_run(root, name):
    run = root / name
    assert (run / "exit").read_text().strip() == "0"
    config = json.loads((run / "config.json").read_text())["effective"]
    assert not (config["dit_layerwise_offload"] or config["dit_cpu_offload"])
    assert config["ulysses_degree"] == 4 and config["cfg_parallel_degree"] == 1
    assert (
        config["component_attention_backend_roles"]["transformer"]["self"]
        == "sparge_sm120"
    )
    overrides = config["component_quantizations"]
    assert overrides in ({"transformer": "fp8"}, {"transformer_2": "fp8"})
    types = [overrides.get(k, "nvfp4") for k in ("transformer", "transformer_2")]
    placement = config.get("component_residency") or {}
    assert placement in ({}, {next(iter(overrides)): "component-offload"})
    assert not config["wan_i2v_fp16_late_convs"]
    assert config["scheduler"] == "WanStepDistillScheduler"
    cases = json.loads((run / "cases.json").read_text())
    refs = {c["id"]: c for c in json.loads((root / "dense01/cases.json").read_text())}
    assert all(refs[c["id"]] == c for c in cases)
    requests = lines(run / "times.jsonl")
    assert len(requests) == len(cases) * 2
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids))
    assert [r["name"].split("-", 1)[1] for r in requests] == ids * 2
    assert [r["warmup"] for r in requests] == [True] * len(ids) + [False] * len(ids)
    evidence = []
    for rank in range(4):
        traces = lines(run / f"steps-rank{rank}.jsonl")
        for row, trace in zip(requests, traces, strict=True):
            assert trace["request_id"] == row["stage_metrics"]["request_id"]
            assert trace["experts"] == ["high", "high", "low", "low"]
            assert trace["timesteps"] == [1000.0, 937.5, 833.3333129882812, 625.0]
        events = lines(run / f"resident-{rank}.jsonl")
        assert len(events) == len(requests) * 4
        for i, ev in enumerate(events):
            step = i % 4
            assert ev["rank"] == rank and ev["step"] == step
            assert ev["expert"] == step // 2 and ev["precision"] == types[step // 2]
            assert ev["linears"] == 400 and ev["active_linears"] >= 320
            mem = ev.pop("resident_bytes")
            assert ev["fp8_component_offload"] == bool(placement)
            expected = {str(step // 2)}
            if i >= 2:
                expected.update(
                    str(k)
                    for k, precision in enumerate(types)
                    if not placement or precision == "nvfp4"
                )
            assert set(mem) == expected, (i, mem, expected)
            evidence.append(
                dict(
                    run=name,
                    request=requests[i // 4]["name"],
                    high_bytes=mem.get("0"),
                    low_bytes=mem.get("1"),
                    **ev,
                )
            )
    return types, [c["id"] for c in cases], evidence


def save(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def repeat_psnr(paths):
    """Compare decoded 8-bit pixels, excluding MP4 container differences."""
    import cv2

    from stage1.quality import frames

    cv2.setNumThreads(1)
    total = sum(
        cv2.norm(a, b, cv2.NORM_L2SQR)
        for a, b in zip(frames(paths[0]), frames(paths[1]), strict=True)
    )
    mse = total / (81 * 720 * 1280 * 3)
    return 10 * math.log10(255**2 / mse) if mse else math.inf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("quality", help="evaluation directory for the mixed configurations")
    p.add_argument("runs", nargs="+")
    p.add_argument(
        "--report-only",
        action="store_true",
        help="Export failed reproducibility probes for diagnosis without accepting them.",
    )
    p.add_argument("--root", type=Path, default=Path(".local/results/stage1"))
    p.add_argument("--out", type=Path, default=Path("reports/nvfp4"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    types = {"headfixed01": ["fp8", "fp8"], "nvformal01": ["nvfp4", "nvfp4"]}
    audit, scores, ids = [], [], []
    for name in args.runs:
        pair, cases, records = check_run(args.root, name)
        assert not ids or cases == ids
        ids = cases
        types[name] = pair
        audit.extend(records)
    for folder in ["headfixed01q", "nvformal01q", args.quality]:
        path = args.root / folder
        assert (path / "exit").read_text().strip() == "0"
        for row in lines(path / "video.jsonl"):
            if row["case"] in ids and row["run"] in types:
                high, low = types[row["run"]]
                video = args.root / row["run"] / (row["name"] + ".mp4")
                assert hashlib.sha256(video.read_bytes()).hexdigest() == row["sha256"]
                with (path / f"{row['run']}-{row['name']}.csv").open() as stream:
                    per_frame = [
                        float(frame["lpips"]) for frame in csv.DictReader(stream)
                    ]
                assert (
                    len(per_frame) == 81 and abs(mean(per_frame) - row["lpips"]) < 1e-6
                )
                if row["run"] in args.runs:
                    idx = int(row["name"].split("-", 1)[0])
                    assert idx < 2 * len(ids) and ids[idx % len(ids)] == row["case"]
                    row["trial"] = 1 + idx // len(ids)
                else:
                    row["trial"] = 1
                if row["trial"] == 1:
                    assert row["latent_mse"] >= 0
                scores.append(
                    dict(high=high, low=low, lpips_last20=mean(per_frame[-20:]), **row)
                )
    failed = []
    for run in types:
        for case in ids:
            subset = [r for r in scores if (r["run"], r["case"]) == (run, case)]
            trials = [1, 2] if run in args.runs else [1]
            assert sorted(r["trial"] for r in subset) == trials
            files = sorted((args.root / run).glob(f"*-{case}.mp4"))
            assert len(files) == (2 if run in args.runs else 3)
            hashes = {hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
            matches = len(hashes) == 1
            psnr = None if matches else repeat_psnr(files)
            if not matches:
                failed.append((run, case))
            for row in subset:
                row["repeat_matches"] = matches
                row["repeat_psnr_db"] = psnr
    if failed:
        print("FAILED repeat check:", failed)
        if not args.report_only:
            raise SystemExit(1)
    save(args.out / "mixed_dispatch.csv", audit)
    save(args.out / "mixed_quality.csv", scores)


if __name__ == "__main__":
    main()
