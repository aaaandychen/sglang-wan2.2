# SPDX-License-Identifier: Apache-2.0
"""Replay variable-length plans, checking both CUDA Graph routing and eager Sage."""

import argparse
import json
from pathlib import Path

import torch
from layer_bench import pack, reference, rel, restore, run_sparse, sb, sr, unpack


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision("highest")
    quantize, _ = sb._load_sm120_sage_ops()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        q, k, v = restore(args.inputs / "step0-layer20.pt")
        rows = torch.cat(
            (
                torch.arange(0, 75600, 945, device=q.device),
                torch.arange(75584, 75600, device=q.device),
            )
        )
        for threshold in (-0.1, 0.10):

            def route():
                return sr.route(q, k, 0.5, prefix_tokens=3600, threshold=threshold)

            for _ in range(3):
                route()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                plan = route()
            results = []
            for step in (0, 3):
                for dst, src in zip(
                    (q, k, v), restore(args.inputs / f"step{step}-layer20.pt")
                ):
                    dst.copy_(src)
                graph.replay()
                expected = route()
                assert torch.equal(plan.counts, expected.counts)
                columns = torch.arange(plan.capacity, device=q.device)
                live = columns < plan.counts[..., None]
                assert torch.equal(plan.index[live], expected.index[live])
                assert torch.all(plan.index[..., :57] == columns[:57])
                quantized = unpack(quantize(*pack((q, k, v))), 75600)
                ref, _ = reference(quantized, rows, plan)
                output = run_sparse((q, k, v), plan)
                diff = rel(output[0, rows].transpose(0, 1), ref)
                assert diff < 0.02 and torch.isfinite(output).all()
                results.append(
                    dict(
                        threshold=threshold,
                        step=step + 1,
                        keep=plan.counts.float().mean().item() / 1182,
                        min_blocks=plan.counts.min().item(),
                        max_blocks=plan.counts.max().item(),
                        relative_l2=diff,
                        selector_replay=True,
                    )
                )
            assert results[0]["keep"] != results[1]["keep"]
            for row in results:
                with (args.out / "variable.jsonl").open("a") as f:
                    print(json.dumps(row), file=f)
                print(row, flush=True)
    torch.cuda.current_stream().wait_stream(stream)


if __name__ == "__main__":
    main()
