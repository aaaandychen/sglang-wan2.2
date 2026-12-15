# SPDX-License-Identifier: Apache-2.0
"""Pair dense and near-dense CUDA event measurements; report the scatter."""

import argparse
import json
from pathlib import Path

import torch
from layer_bench import dense, restore, run_sparse, sr


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=11)
    a = p.parse_args()
    scratch = torch.empty(192 << 20, device="cuda", dtype=torch.uint8)
    for step in (0, 3, 1, 2):
        xs = restore(a.inputs / f"step{step}-layer20.pt")
        q, k, _ = xs

        def call(rate):
            if rate == 0:
                return dense(xs)
            return run_sparse(xs, sr.route(q, k, rate / 100))

        rates = [0, 50, 90, 93, 95, 97, 99, 100]
        for _ in range(2):
            for rate in rates:
                call(rate)
        torch.cuda.synchronize()
        data = []
        for rep in range(a.repeats):
            for rate in rates[rep % len(rates) :] + rates[: rep % len(rates)]:
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                scratch.zero_()
                start.record()
                call(rate)
                end.record()
                data.append((rep, rate, start, end))
        torch.cuda.synchronize()
        with (a.out / "near.jsonl").open("a") as f:
            for rep, rate, start, end in data:
                row = dict(step=step, rep=rep, pct=rate, ms=start.elapsed_time(end))
                print(json.dumps(row), file=f)
        print("completed", step, flush=True)


if __name__ == "__main__":
    main()
