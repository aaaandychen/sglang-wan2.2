"""Validate a --reference-pass run. Keep reference D2H time out of benchmark rows."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path
import cv2
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--repeat", type=int, default=2)
    args = parser.parse_args()
    p = args.run
    rows = [json.loads(s) for s in (p / "times.jsonl").read_text().splitlines()]
    cases = json.loads((p / "cases.json").read_text())
    assert len(cases) == 10 and len(rows) == 10 * (1 + args.repeat)
    report = {}
    for case in cases:
        key = case["id"]
        related = [v for v in rows if v["name"].split("-", 1)[1] == key]
        assert (
            len(related) == args.repeat + 1
            and related[0]["warmup"]
            and all(not v["warmup"] for v in related[1:])
        )
        ref = related[0]["name"]
        x = torch.load(p / (ref + ".pt"), map_location="cpu", weights_only=True)
        assert x.shape == (1, 16, 21, 90, 160) and torch.isfinite(x).all()
        hashes = []
        for row in related:
            path = p / (row["name"] + ".mp4")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest not in hashes:
                cap = cv2.VideoCapture(str(path))
                try:
                    assert cap.get(cv2.CAP_PROP_FPS) == case["fps"]
                    for i in range(case["num_frames"]):
                        ok, img = cap.read()
                        assert ok and img.shape == (720, 1280, 3), (path, i)
                    assert not cap.read()[0]
                finally:
                    cap.release()
            hashes.append(digest)
        times = [v["wall"] for v in related[1:]]
        report[key] = {
            "ref": ref,
            "times": times,
            "mean": statistics.mean(times),
            "same_mp4": len(set(hashes)) == 1,
            "sha256": hashes[0],
        }
    result = {
        "cases": report,
        "mean": statistics.mean(v["mean"] for v in report.values()),
        "slowest_case": max(report, key=lambda k: report[k]["mean"]),
        "slowest_run": max(v["wall"] for v in rows if not v["warmup"]),
        "peak_mb": max(v["peak_mb"] for v in rows if not v["warmup"]),
    }
    (p / "suite.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    main()
