# SPDX-License-Identifier: Apache-2.0
"""Summarize validated four-rank replays without pooling steps or devices."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median


def records(root, prefix):
    if (root / "exit").read_text().strip() != "0":
        raise ValueError(f"Incomplete experiment {root}")
    for line in (root / "log").read_text().splitlines():
        if line.startswith(prefix + " "):
            yield json.loads(line[len(prefix) + 1 :])


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def measure(path):
    data = list(records(path, "USP"))
    seen = {}
    for row in data:
        key = row["step"], row["variant"]
        assert row["layer"] == 20 and 0 < row["ms"] < float("inf")
        values = seen.setdefault(key, {})
        assert row["turn"] not in values
        values[row["turn"]] = row["ms"]
    labels = {variant for _, variant in seen}
    if "bf16_2" in labels:
        base = "bf16_2"
    elif "bf16_5" in labels:
        base = "bf16_5"
    else:
        base = "overlap"
    summary = []
    assert len(seen) > 0
    for (step, variant), values in sorted(seen.items()):
        reference = seen[step, base]
        assert values.keys() == reference.keys() == set(range(len(reference)))
        diff = [reference[i] - t for i, t in values.items()]
        summary.append(
            dict(
                run=path.name,
                step=step + 1,
                variant=variant,
                reference=base,
                n=len(diff),
                median_ms=median(values.values()),
                mean_ms=mean(values.values()),
                median_saved_ms=median(diff),
                wins=sum(d > 0 for d in diff),
            )
        )
    return summary


def depth(path):
    data = list(records(path, "DEPTH"))
    expected = {
        (sample, turn, n)
        for sample in (5, 7, 10)
        for turn in range(3)
        for n in (2, 3, 4)
    }
    assert len(data) == len(expected)
    assert {(r["sample"], r["turn"], r["depth"]) for r in data} == expected
    assert all(r["finite"] and r["ms"] > 0 and r["rgb_mse"] > 0 for r in data)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--depth", action="store_true")
    args = p.parse_args()
    parse = depth if args.depth else measure
    save(args.csv, [row for run in args.runs for row in parse(run)])
