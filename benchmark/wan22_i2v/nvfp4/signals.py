# SPDX-License-Identifier: Apache-2.0
"""Locate the first mismatch in four-step Wan probes without loading GPU tensors."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    if path.suffix == ".pt":
        # Serialization includes the archive name. Compare the tensor itself.
        import torch

        value = torch.load(path, map_location="cpu", weights_only=True)
        assert value.shape == (1, 16, 21, 90, 160)
        assert value.dtype == torch.float32 and torch.isfinite(value).all()
        return hashlib.sha256(value.contiguous().numpy()).hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(root):
    assert (root / "exit").read_text().strip() == "0"
    requests = read(root / "times.jsonl")
    ids = [case["id"] for case in json.loads((root / "cases.json").read_text())]
    assert ids and len(ids) == len(set(ids))
    assert [r["warmup"] for r in requests] == [True] * len(ids) + [False] * len(ids)
    assert [r["name"].split("-", 1)[1] for r in requests] == ids * 2
    assert all("timesteps" in r for r in requests)
    expected = [(0, "text"), (0, "image")]
    for i in range(4):
        expected.extend([(i, "latent"), (i, "velocity")])
    signals = {r["name"]: {} for r in requests}
    for rank in range(4):
        rows = read(root / f"signals-{rank}.jsonl")
        assert len(rows) == len(requests) * len(expected)
        traces = read(root / f"steps-rank{rank}.jsonl")
        for j, (req, trace) in enumerate(zip(requests, traces, strict=True)):
            assert trace["experts"] == ["high", "high", "low", "low"]
            assert trace["request_id"] == req["stage_metrics"]["request_id"]
            assert (
                trace["timesteps"]
                == req["timesteps"]
                == [1000.0, 937.5, 833.3333129882812, 625.0]
            )
            current = signals[req["name"]]
            for k, (step, tag) in enumerate(expected):
                row = rows[j * len(expected) + k]
                assert (row["rank"], row["step"], row["tag"]) == (rank, step, tag)
                if tag == "text":
                    assert (
                        row["shape"] == [1, 512, 4096]
                        and row["dtype"] == "torch.float32"
                    )
                else:
                    channels = 20 if tag == "image" else 16
                    assert row["shape"] == [1, channels, 21, 90, 160]
                    assert row["dtype"] == "torch.bfloat16"
                current.setdefault(f"{step + 1}_{tag}", []).append(row["sha256"])
    for name, current in signals.items():
        for ext in ("pt", "mp4"):
            current[ext] = [digest(root / (name + "." + ext))]
    return ids, list(signals.values())


def compare(label, ids, first, second):
    for case, a, b in zip(ids, first, second, strict=True):
        assert list(a) == list(b)
        diffs = {}
        for tag in a:
            changed = [
                str(i)
                for i, (x, y) in enumerate(zip(a[tag], b[tag], strict=True))
                if x != y
            ]
            diffs[tag] = (
                ("changed" if tag in ("pt", "mp4") else ",".join(changed))
                if changed
                else ""
            )
        mismatch = next((tag for tag in diffs if diffs[tag]), "")
        yield dict(comparison=label, case=case, first_mismatch=mismatch, **diffs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--require-same",
        action="store_true",
        help="Fail on cross-run discrepancies too.",
    )
    args = p.parse_args()
    results = []
    first = None
    cases = json.loads((args.runs[0] / "cases.json").read_text())
    failed = False
    for root in args.runs:
        assert json.loads((root / "cases.json").read_text()) == cases
        ids, runs = collect(root)
        baseline, repeat = runs[: len(ids)], runs[len(ids) :]
        checked = list(compare(root.name, ids, baseline, repeat))
        failed |= any(row["first_mismatch"] for row in checked)
        results.extend(checked)
        if first is None:
            first = root.name, ids, baseline
        else:
            assert ids == first[1]
            results.extend(
                compare(first[0] + " vs " + root.name, ids, first[2], baseline)
            )
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(results[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(results)
    print(args.out.read_text())
    if args.require_same:
        failed |= any(row["first_mismatch"] for row in results)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
