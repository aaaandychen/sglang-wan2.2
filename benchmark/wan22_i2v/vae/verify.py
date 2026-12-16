# SPDX-License-Identifier: Apache-2.0
"""Compare two complete ten-case runs, matching every timed request to its reference."""

import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path
from statistics import mean, median

import torch


def read(path):
    if (path / "exit").read_text().strip() != "0":
        raise RuntimeError(f"Incomplete run {path}")
    times = [json.loads(row) for row in (path / "times.jsonl").read_text().splitlines()]
    assert (
        len(times) == 30 and [r["warmup"] for r in times] == [True] * 10 + [False] * 20
    )
    text = (path / "log").read_text()
    for stage in ["ImageVAEEncodingStage", "DenoisingStage", "DecodingStage"]:
        values = re.findall(r"\[" + stage + r"\] finished in ([\d.]+) seconds", text)
        for row, elapsed in zip(times, values, strict=True):
            row[stage] = float(elapsed)
    for rank in range(4):
        traces = (path / f"steps-rank{rank}.jsonl").read_text().splitlines()
        for row, line in zip(times, traces, strict=True):
            trace = json.loads(line)
            assert trace["request_id"] == row["stage_metrics"]["request_id"]
            assert trace["experts"] == ["high", "high", "low", "low"]
            assert trace["timesteps"] == [1000.0, 937.5, 833.3333129882812, 625.0]
            if rank == 0:
                for i, elapsed in enumerate(trace["ms"]):
                    row[f"{trace['experts'][i]}_{i + 1}_rank0_ms"] = elapsed
                snap = row["stage_metrics"]["memory_snapshots"]["after_forward"]
                row["allocated_mb"] = snap["peak_allocated_mb"]
                row["reserved_mb"] = snap["peak_reserved_mb"]
    return times


def paired_interval(rows, metric):
    """Resample inputs, never treating the two runs of one input as independent."""
    by_case = {}
    for row in rows:
        case = row["request"].split("-", 1)[1]
        by_case.setdefault(case, []).append(float(row["saved_" + metric]))
    assert len(by_case) == 10 and all(len(v) == 2 for v in by_case.values())
    deltas = [mean(v) for v in by_case.values()]
    rng = random.Random(42)
    n = len(deltas)
    samples = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(10000))
    return samples[250], samples[9749]


def compare(
    base, run, out, *, late=False, overlap=False, retune=False, halo=False, lowbit=False
):
    assert (base / "cases.json").read_bytes() == (run / "cases.json").read_bytes()
    if lowbit:
        halo = True  # Both use fused FP16 halos and the same five groups.
    configs = []
    for path, candidate in [(base, False), (run, True)]:
        cfg = json.loads((path / "config.json").read_text())
        effective = cfg["effective"]
        assert effective.get("wan_i2v_reuse_prefix", False) == (
            candidate or late or overlap or retune or halo
        )
        depth = effective.get("wan_i2v_fp16_late_convs", 0)
        if depth is True:  # Older runs used a flag for the last two blocks.
            depth = 2
        argv = cfg["argv"]
        groups = effective.get("ulysses_pipeline_groups", -1)
        if halo:
            assert (groups, depth) == (5, 4)
            if lowbit:
                assert effective.pop("wan_lowbit_ulysses", False) == candidate
                marker = "Wan SM120 low-bit Ulysses active on sparse steps"
                assert (marker in (path / "log").read_text()) == candidate
            assert (
                effective == json.loads((base / "config.json").read_text())["effective"]
            )
        elif retune:
            # Isolate the communication and decoder changes. The decoder
            # consumes the final latent and cannot change the DiT outputs.
            assert groups in (2, 5, 10) and depth in (2, 3, 4)
            i = argv.index("--wan-i2v-fp16-late-convs")
            if argv[i + 1] != "--quality":
                assert argv.pop(i + 1) == str(depth)
            else:
                assert depth == 2
            assert argv[i + 1 : i + 3] == ["--quality", "high"]
            if not candidate:
                assert (groups, depth) == (2, 2)
            else:
                assert (groups, depth) != (2, 2)
        else:
            assert depth == (2 if (candidate and late) or overlap else 0)
            assert groups == (2 if candidate and overlap else -1)
        if groups > 1:
            assert (
                f"MeanSim SM120 Ulysses pipeline active: {groups} groups"
                in (path / "log").read_text()
            )
        if candidate and not overlap and not retune and not halo:
            if late:
                i = argv.index("--wan-i2v-fp16-late-convs")
                assert argv[i + 1 : i + 3] == ["--quality", "high"]
                del argv[i : i + 3]
            else:
                argv.remove("--wan-i2v-reuse-prefix")
        configs.append(argv)
    assert configs[0] == configs[1], "Other launch flags changed"
    variant = (
        "candidate"
        if retune or halo
        else "overlap" if overlap else "late" if late else "reuse"
    )
    reference_hashes = {}
    results = []
    for a, b in zip(read(base), read(run), strict=True):
        assert a["name"] == b["name"]
        key = a["name"]
        if a["warmup"]:
            x, y = [
                torch.load(
                    folder / (key + ".pt"), map_location="cpu", weights_only=True
                )
                for folder in (base, run)
            ]
            torch.testing.assert_close(
                x, y, rtol=0, atol=0, msg=f"Final latent mismatch: {key}"
            )
        hashes = [
            hashlib.sha256((folder / (key + ".mp4")).read_bytes()).hexdigest()
            for folder in (base, run)
        ]
        if not late and not (retune and depth != 2):
            assert hashes[0] == hashes[1], f"Encoded output changed: {key}"
        sample = key.split("-", 1)[1]
        if a["warmup"]:
            reference_hashes[sample] = hashes
            continue
        assert reference_hashes[sample] == hashes, f"Non-reproducible MP4 for {key}"
        pair = dict(request=key, sha256=hashes[1])
        for label in (
            "ImageVAEEncodingStage",
            "DenoisingStage",
            "DecodingStage",
            "wall",
            "allocated_mb",
            "reserved_mb",
            "high_1_rank0_ms",
            "high_2_rank0_ms",
            "low_3_rank0_ms",
            "low_4_rank0_ms",
        ):
            pair["original_" + label] = a[label]
            pair[f"{variant}_{label}"] = b[label]
            pair["saved_" + label] = a[label] - b[label]
        results.append(pair)
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    stages = ("ImageVAEEncodingStage", "DenoisingStage", "DecodingStage")
    for metric in (*stages, "wall"):
        xs = [r["saved_" + metric] for r in results]
        print(
            metric,
            dict(
                mean_saved_s=mean(xs),
                median_saved_s=median(xs),
                wins=sum(x > 0 for x in xs),
                paired_95pct_s=paired_interval(results, metric),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("csv", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--overlap",
        action="store_true",
        help="Compare identical late decode runs with two-group Ulysses off and on.",
    )
    mode.add_argument(
        "--late",
        action="store_true",
        help="Compare prefix vs. FP16 decode. Require equal latents and per-run deterministic MP4s.",
    )
    mode.add_argument(
        "--retune",
        action="store_true",
        help="Compare two-group, two-block decode to the same model with new groups or depth.",
    )
    mode.add_argument(
        "--halo",
        "--same-config",
        action="store_true",
        help="Same five-group four-block config. Require identical latents and MP4s.",
    )
    mode.add_argument(
        "--lowbit",
        action="store_true",
        help="Compare BF16 vs. pre-exchange QKV quantization with identical outputs.",
    )
    args = p.parse_args()
    compare(
        args.base,
        args.run,
        args.csv,
        late=args.late,
        overlap=args.overlap,
        retune=args.retune,
        halo=args.halo,
        lowbit=args.lowbit,
    )
