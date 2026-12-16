# SPDX-License-Identifier: Apache-2.0
"""Layer-20 Ulysses-4 replay. No model or weight changes. Optional Sage payloads for sparse steps."""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from sglang.kernels.ops.attention.fp8_fa_sm120 import fp8_attention
from sglang.multimodal_gen.runtime.distributed import parallel_state as ps
from sglang.multimodal_gen.runtime.layers.attention.backends.sparge_sm120_router import (
    route,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn import (
    _sm120_sage_fp8_sparse_attention,
)
from sglang.multimodal_gen.runtime.layers.usp import (
    _usp_input_all_to_all_qkv,
    _usp_output_all_to_all,
)

S, H, D = 75600, 40, 128
N, L = S // 4, H // 4


def check_equal(actual, expected, label):
    err = (actual.float() - expected.float()).abs().amax()
    dist.all_reduce(err, op=dist.ReduceOp.MAX)
    if err.item() != 0:
        raise ValueError(
            f"{label}: max absolute difference across ranks = {err.item()}"
        )


class Replay:
    def __init__(self, capture, schedule, step, rank):
        record = torch.load(
            capture / f"step{step}-rank{rank}.pt", map_location="cpu", weights_only=True
        )
        assert (record["step"], record["rank"], record["layer"]) == (step, rank, 20)
        self.scale = record["scale"]
        self.group = ps.get_sp_group().ulysses_group
        assert (
            dist.get_rank(self.group) == rank and dist.get_world_size(self.group) == 4
        )
        # Invert the captured post-exchange layout. Clone because USP can
        # recycle the same output staging buffer for the next collective.
        q, k, v, out = (
            _usp_output_all_to_all(t.cuda(), head_dim=2).clone() for t in record["qkvo"]
        )
        self.inputs = (q, k, v)
        assert all(x.shape == (1, N, H, D) and x.is_contiguous() for x in self.inputs)
        self.reference = out
        self.keep = schedule["step_keep"][step]
        self.cap = schedule["head_capacity"]
        row = schedule["head_blocks"][step]
        self.counts = tuple(row[20][L * rank : L * (rank + 1)]) if row else ()
        assert (step == 0 and self.keep == 1) or len(self.counts) == L
        self.comm = torch.cuda.Stream()
        # Receive into distinct storage. The normal USP scratch for QKV
        # aliases consecutive results and cannot outlive the next exchange.
        self.send = q.new_empty((4, N, 3, L // 2, D))
        self.recv = [torch.empty_like(self.send) for _ in range(2)]
        self.returned = q.new_empty((4, N, L // 2, D))
        self.parts = [
            [
                x.view(N, 4, L, D).transpose(0, 1)[:, :, i : i + L // 2]
                for x in self.inputs
            ]
            for i in (0, L // 2)
        ]

    def attention(self, q, k, v, offset):
        if self.keep == 1:
            return fp8_attention(q[0], k[0], v[0], softmax_scale=self.scale)[
                0
            ].unsqueeze(0)
        heads = q.shape[2]
        plan = route(
            q,
            k,
            self.keep,
            head_blocks=self.counts[offset : offset + heads],
            head_capacity=self.cap,
        )
        return _sm120_sage_fp8_sparse_attention(
            q, k, v, plan.index, plan.capacity, self.scale, plan.counts
        )

    def grouped(self, groups):
        # Exercise the serving implementation including its staging buffers.
        from sglang.multimodal_gen.runtime.layers.usp import (
            ulysses_head_group_pipelined_attention,
        )

        def attend(q, k, v, *, head_offset):
            if self.keep == 1:
                q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
            return self.attention(q[None], k[None], v[None], head_offset)[0]

        return ulysses_head_group_pipelined_attention(
            *(x[0] for x in self.inputs), attend, groups, pass_head_offset=True
        )[None]

    def original(self):
        with torch.cuda.nvtx.range("qkv_exchange"):
            xs = _usp_input_all_to_all_qkv(*self.inputs)
        with torch.cuda.nvtx.range("attention"):
            result = self.attention(*xs, offset=0)
        with torch.cuda.nvtx.range("output_exchange"):
            return _usp_output_all_to_all(result, head_dim=2)

    def exchange(self, i):
        # Assign five heads per destination, not the first 20 global heads.
        # Keep H and D contiguous within a token for the dense FP8 kernel.
        torch.stack(self.parts[i], dim=2, out=self.send)
        dist.all_to_all_single(self.recv[i], self.send, group=self.group)

    def calculate(self, i):
        xs = self.recv[i].view(1, S, 3, L // 2, D).unbind(2)
        with torch.cuda.nvtx.range("attention"):
            return self.attention(*xs, offset=i * (L // 2))

    def send_back(self, partial, output, i):
        dist.all_to_all_single(
            self.returned, partial.contiguous().view_as(self.returned), group=self.group
        )
        output.view(N, 4, L, D)[:, :, i * (L // 2) : (i + 1) * (L // 2)].copy_(
            self.returned.transpose(0, 1)
        )

    def split(self, overlap):
        compute = torch.cuda.current_stream()
        comm = self.comm if overlap else compute
        output = torch.empty_like(self.inputs[0])
        if overlap:
            comm.wait_stream(compute)
        with torch.cuda.stream(comm), torch.cuda.nvtx.range("qkv_exchange"):
            self.exchange(0)
        if overlap:
            compute.wait_stream(comm)
        with torch.cuda.stream(comm), torch.cuda.nvtx.range("qkv_exchange"):
            self.exchange(1)
        first = self.calculate(0)
        if overlap:
            first_done = compute.record_event()
            compute.wait_stream(comm)  # wait for QKV1 only, not the O0 return
            comm.wait_event(first_done)
        with torch.cuda.stream(comm), torch.cuda.nvtx.range("output_exchange"):
            self.send_back(first, output, 0)
        second = self.calculate(1)
        if overlap:
            comm.wait_stream(compute)
        with torch.cuda.stream(comm), torch.cuda.nvtx.range("output_exchange"):
            self.send_back(second, output, 1)
        if overlap:
            compute.wait_stream(comm)
        return output


def profile(job, step, rank, repeat, lowbit, sweep, direct=False):
    variants = (
        ("original", job.original),
        ("split_serial", lambda: job.split(False)),
        ("overlap", lambda: job.split(True)),
    )
    if sweep:
        variants = tuple((f"bf16_{n}", lambda n=n: job.grouped(n)) for n in (2, 5, 10))
    if lowbit and job.keep != 1:
        from lowbit import execute, pipelined

        check_equal(execute(job, verify=True), job.reference, "quantized exchange")
        variants += (
            ("lowbit", lambda: execute(job)),
            ("lowbit2", lambda: pipelined(job)),
            ("lowbit5", lambda: pipelined(job, 5)),
        )
    if direct:
        from lowbit import execute, pipelined

        check_equal(
            execute(job, verify=True, direct=True, compact=True),
            job.reference,
            "compact exchange",
        )
        variants = (
            ("bf16_5", lambda: job.grouped(5)),
            ("lowbit5", lambda: pipelined(job, 5)),
            ("direct5", lambda: pipelined(job, 5, direct=True)),
            ("compact5", lambda: pipelined(job, 5, direct=True, compact=True)),
        )
    for label, fn in variants:
        check_equal(fn(), job.reference, label)
    for turn in range(repeat):
        shift = turn % len(variants)
        for label, fn in variants[shift:] + variants[:shift]:
            torch.cuda.synchronize()
            dist.barrier()
            torch.cuda.synchronize()
            with torch.cuda.nvtx.range(f"usp/{label}/step{step}/turn{turn}"):
                start = time.perf_counter()
                y = fn()
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - start) * 1000
            duration = torch.tensor(elapsed, device="cuda")
            dist.all_reduce(duration, op=dist.ReduceOp.MAX)
            check_equal(y, job.reference, label)
            if rank == 0:
                print(
                    "USP",
                    json.dumps(
                        dict(
                            step=step,
                            layer=20,
                            turn=turn,
                            variant=label,
                            ms=duration.item(),
                        )
                    ),
                    flush=True,
                )
            del y


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture", type=Path)
    ap.add_argument("--lowbit", action="store_true")
    ap.add_argument("--direct", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--repeat", type=int, default=12)
    ap.add_argument(
        "--steps", type=int, choices=range(4), nargs="+", default=[1, 2, 3, 0]
    )
    args = ap.parse_args()
    if args.direct and (0 in args.steps or args.lowbit or args.sweep):
        ap.error("--direct requires --steps from 1, 2, 3 and no other sweep")
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 4
    torch.cuda.set_device(rank)
    cfg = json.loads((args.capture / "head603020.json").read_text())
    from sglang.multimodal_gen.runtime.server_args.server_args import (
        prepare_server_args,
        set_global_server_args,
    )

    set_global_server_args(
        prepare_server_args(
            [
                "--model-path",
                "/models/Wan2.2-I2V-A14B-Diffusers",
                "--num-gpus",
                "4",
                "--ulysses-degree",
                "4",
                "--enable-cfg-parallel",
                "false",
            ]
        )
    )
    ps.init_distributed_environment(
        world_size=4, rank=rank, local_rank=rank, backend="nccl"
    )
    ps.initialize_model_parallel(
        sequence_parallel_degree=4, ulysses_degree=4, backend="nccl"
    )
    try:
        for step in args.steps:
            job = Replay(args.capture, cfg, step, rank)
            profile(job, step, rank, args.repeat, args.lowbit, args.sweep, args.direct)
            del job
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


if __name__ == "__main__":
    main()
