"""Run via torchrun --master-addr=127.0.0.1 --master-port=29568 --nproc-per-node=4 in the Wan benchmark container."""

import json
import os

import torch
import torch.distributed as dist

from sglang.multimodal_gen.runtime.distributed import parallel_state as ps
from sglang.multimodal_gen.runtime.layers.usp import (
    _usp_input_all_to_all_qkv,
    _usp_output_all_to_all,
)
from sglang.kernels.ops.attention.fp8_fa_sm120.plan import fp8_attention


def exercise(rank, use_attention):
    def layer():
        q, k, v = _usp_input_all_to_all_qkv(*inputs)
        assert q.shape == (1, 75600, 10, 128)
        if use_attention:
            output, _ = fp8_attention(q[0], k[0], v[0])
            x = output.unsqueeze(0)
        else:
            x = q + k + v
        return _usp_output_all_to_all(x, head_dim=2)

    def refresh(seed):
        torch.manual_seed(seed + rank)
        for x in inputs:
            x.normal_()

    inputs = [
        torch.empty((1, 18900, 40, 128), device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    ]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        refresh(200)
        for _ in range(4):
            layer()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = layer()
        errors = []
        for seed in range(12):
            refresh(900 + seed)
            reference = layer().clone()
            graph.replay()
            errors.append((reference - result).abs().amax())
        errors = torch.stack(errors).float()
        dist.all_reduce(errors, op=dist.ReduceOp.MAX)
        torch.cuda.synchronize()
        assert torch.isfinite(errors).all()
        row = dict(
            attention=use_attention,
            replays=len(errors),
            max_abs=errors.max().item(),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        if rank == 0:
            print("GRAPH_RESULT", json.dumps(row), flush=True)
        assert row["max_abs"] == 0


def main():
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 4
    torch.cuda.set_device(rank)
    ps.init_distributed_environment(
        world_size=4, rank=rank, local_rank=rank, backend="nccl"
    )
    ps.initialize_model_parallel(
        sequence_parallel_degree=4, ulysses_degree=4, backend="nccl"
    )
    if rank == 0:
        print(
            torch.__version__, torch.version.cuda, torch.cuda.nccl.version(), flush=True
        )
    for attention in (False, True):
        torch.cuda.reset_peak_memory_stats()
        exercise(rank, attention)
        dist.barrier()
    ps.destroy_model_parallel()
    ps.destroy_distributed_environment()


if __name__ == "__main__":
    main()
