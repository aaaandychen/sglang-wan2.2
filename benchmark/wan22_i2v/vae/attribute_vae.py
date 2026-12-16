# SPDX-License-Identifier: Apache-2.0
"""Attribute an existing four-rank Nsight trace to Wan VAE stages (CPU only)."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from profile_report import MS, merged_ns
from trace_diagnosis import load


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def events(root):
    db, _, _, threads, gpus = load(root)
    db.close()
    for gpu, ev in gpus.items():
        for tid, ranges in threads.items():
            scopes = []
            index = 0
            chunks = Counter()
            for a, b, k, _, t in sorted(
                (x for x in ev if x[3] == tid), key=lambda x: x[4]
            ):
                while index < len(ranges) and ranges[index][0] <= t:
                    left, right, module = ranges[index]
                    path = module.split(" in=")[0].split(".")[2:]
                    stage = path[0]
                    if len(path) == 1:
                        chunks[stage] += 1
                    scopes.append((right, path))
                    index += 1
                scopes = [entry for entry in scopes if t < entry[0]]
                if not scopes:
                    continue
                path = scopes[-1][1]
                stage = path[0]
                part = (
                    ".".join(
                        path[1:3]
                        if path[1:2] in (["up_blocks"], ["down_blocks"])
                        else path[1:2]
                    )
                    or "other"
                )
                yield gpu, stage, chunks[stage] - 1, part, ".".join(path[1:]), k, a, b


def analyze(root, out):
    spans = defaultdict(list)
    selected = defaultdict(list)
    breakdown = defaultdict(Counter)
    modules = defaultdict(Counter)
    for g, stage, i, part, path, k, a, b in events(root):
        spans[g, stage, i].append((a, b))
        if stage == "encoder":
            depth = (
                int(part.split(".")[1])
                if part.startswith("down_blocks.")
                else -1
                if part == "conv_in"
                else 99
            )
            for layer, first in [(2, 4), (5, 6), (8, 11)]:
                if depth <= layer:
                    if i > first:
                        selected[g, layer].append((a, b))
                    break
        if stage == "decoder":
            breakdown[g, part][k] += (b - a) / MS
            modules[g, part][path] += (b - a) / MS
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for g in range(4):
        for stage in ["encoder", "decoder"]:
            chunks = {i for gpu, kind, i in spans if (gpu, kind) == (g, stage)}
            if chunks != set(range(21)):
                raise ValueError(f"Expected 21 {stage} chunks, got {sorted(chunks)}")
            active = merged_ns([x for i in chunks for x in spans[g, stage, i]]) / MS
            print(g, stage, round(active, 2))
        candidates = [merged_ns(selected[g, i]) / MS for i in (2, 5, 8)]
        union = merged_ns([x for i in (2, 5, 8) for x in selected[g, i]]) / MS
        rows.append(
            dict(
                gpu=g,
                conv_to_2_ms=candidates[0],
                blocks_3_5_ms=candidates[1],
                blocks_6_8_ms=candidates[2],
                candidate_active_ms=union,
            )
        )
        print("candidates", g, *(round(n, 2) for n in candidates + [union]))
    write_csv(out / "prefix.csv", rows)
    write_csv(
        out / "decoder_kernels.csv",
        [
            dict(gpu=g, part=part, kernel=k, ms=round(ms, 5))
            for (g, part), counts in sorted(breakdown.items())
            for k, ms in counts.most_common()
        ],
    )
    write_csv(
        out / "decoder_modules.csv",
        [
            dict(gpu=g, part=part, path=path, ms=round(ms, 5))
            for (g, part), counts in sorted(modules.items())
            for path, ms in counts.most_common()
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    analyze(args.trace_dir, args.out)
