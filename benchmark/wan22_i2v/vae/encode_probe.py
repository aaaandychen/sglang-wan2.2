# SPDX-License-Identifier: Apache-2.0
"""Validate Wan I2V zero-tail feature reuse across four spatial shards."""

import argparse
import json
import os
import time

import torch
import torch.distributed as dist
from PIL import Image
from sglang.multimodal_gen.runtime.distributed import parallel_state as ps
from sglang.multimodal_gen.runtime.loader.component_loaders.vae_loader import VAELoader
from sglang.multimodal_gen.runtime.models.vaes.wanvae import feat_idx
from sglang.multimodal_gen.runtime.server_args.server_args import (
    prepare_server_args,
    set_global_server_args,
)
from sglang.multimodal_gen.runtime.utils.vision import preprocess_image


def read_image(case):
    with Image.open(f"/cases/images/{case}.png") as image:
        return preprocess_image(
            image.convert("RGB"), device=torch.device("cuda")
        ).unsqueeze(2)


def measure(vae, image, frames, optimized):
    # Both paths construct their inputs inside the timed interval. Neither
    # samples the posterior or synchronizes until the complete encode is done.
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if optimized:
        posterior = vae.encode(image, i2v_frames=frames)
    else:
        zeros = image.new_zeros((*image.shape[:2], frames - 1, *image.shape[-2:]))
        posterior = vae.encode(torch.cat([image, zeros], dim=2))
    torch.cuda.synchronize()
    stats = torch.tensor(
        [
            (time.perf_counter() - start) * 1000,
            torch.cuda.max_memory_allocated() / 2**20,
        ],
        device=image.device,
    )
    dist.all_reduce(stats, op=dist.ReduceOp.MAX)
    return posterior.parameters, stats.tolist()


def compare(vae, image, case, rank, repeat):
    # Alternate the order on each input. Keep reference tensors off device
    # between runs so that the second measurement has the same memory budget.
    for iteration in range(-1, repeat):
        order = [False, True] if iteration % 2 == 0 else [True, False]
        pairs = {}
        for opt in order:
            x, stats = measure(vae, image, 81, opt)
            pairs[opt] = (x.cpu(), stats)
            del x
        baseline, ref_stats = pairs[False]
        candidate, new_stats = pairs[True]
        assert baseline.shape == candidate.shape == (1, 32, 21, 90, 160)
        errors = (baseline - candidate).abs().amax(dim=(0, 1, 3, 4)).cuda()
        dist.all_reduce(errors, op=dist.ReduceOp.MAX)
        row = dict(
            case=case,
            iteration=iteration,
            baseline_ms=ref_stats[0],
            reuse_ms=new_stats[0],
            baseline_peak_mib=ref_stats[1],
            reuse_peak_mib=new_stats[1],
            max_abs_per_frame=errors.tolist(),
        )
        if rank == 0:
            print("COMPARE", json.dumps(row), flush=True)
        if not all(d == 0.0 for d in row["max_abs_per_frame"]):
            raise RuntimeError(
                "Encoder posterior differs, do not benchmark the pipeline"
            )


# Chunk 0 is the reference image. Subsequent chunks each cover four frames.
# After down_blocks[2], [5] and [8] the temporal receptive fields span
# 11, 21 and 41 input frames. The earliest outputs of the candidate chunks
# end at input frames 13, 22 and 44, respectively (zero-based).
CANDIDATES = {2: 4, 5: 6, 8: 11}


def inspect_blocks(vae, src, case, rank):
    """Compare every later chunk to the proposed reuse point on every rank."""
    saved, checks, slots, handles = {}, {}, {}, []
    chunk = -1

    def advance(_module, _args):
        nonlocal chunk
        chunk += 1

    def hook(index, first):
        def collect(module, inputs, output):
            if chunk == first:
                saved[index] = output.clone()
                slots[index] = feat_idx.get()
                checks[index] = []
            elif chunk > first:
                assert output.shape == saved[index].shape
                assert feat_idx.get() == slots[index]
                checks[index].append((output - saved[index]).abs().amax())

        return collect

    handles.append(vae.encoder.register_forward_pre_hook(advance))
    for index, first in CANDIDATES.items():
        handles.append(
            vae.encoder.down_blocks[index].register_forward_hook(hook(index, first))
        )
    try:
        vae.encode(src)
    finally:
        for handle in handles:
            handle.remove()
    assert chunk == (src.shape[2] - 1) // 4
    ok = True
    for index, first in CANDIDATES.items():
        assert len(checks[index]) == chunk - first
        delta = torch.stack(checks[index])
        dist.all_reduce(delta, op=dist.ReduceOp.MAX)
        errors = delta.tolist()
        ok = ok and all(x == 0 for x in errors)
        if rank == 0:
            print(
                "PREFIX",
                json.dumps(
                    dict(
                        case=case,
                        layer=index,
                        chunk=first,
                        cache_slot=slots[index],
                        shape=list(saved[index].shape),
                        max_abs_per_later_chunk=errors,
                    )
                ),
                flush=True,
            )
    if not ok:
        raise RuntimeError(f"Cannot reuse a changing prefix for {case}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=[
            "inspect",
            "inspect-all",
            "compare",
            "compare-all",
            "decode",
            "rgb24",
            "depth",
            "halo",
            "epilogue",
        ],
    )
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 4
    torch.cuda.set_device(rank)
    root = "/models/Wan2.2-I2V-A14B-Diffusers"
    cfg = prepare_server_args(
        [
            "--model-path",
            root,
            "--num-gpus",
            "4",
            "--ulysses-degree",
            "4",
            "--enable-cfg-parallel",
            "false",
            "--vae-tiling",
            "true",
            "--disable-conditioning-cache",
            "--scheduler-class-override",
            "WanStepDistillScheduler",
        ]
    )
    set_global_server_args(cfg)
    ps.init_distributed_environment(
        world_size=4, rank=rank, local_rank=rank, backend="nccl"
    )
    ps.initialize_model_parallel(
        sequence_parallel_degree=4, ulysses_degree=4, backend="nccl"
    )
    try:
        loader = VAELoader()
        vae, _ = loader.load(
            root + "/vae",
            cfg,
            component_name="vae",
            transformers_or_diffusers=loader.expected_library,
        )
        vae = vae.eval().to(device="cuda", dtype=torch.float32)
        vae.enable_tiling()
        assert vae.use_feature_cache and vae.encoder.use_parallel_encode
        if args.mode == "rgb24":
            from decode_compare import before_codec

            before_codec(vae, cfg, rank)
            return
        if args.mode in ("halo", "epilogue"):
            from decode_compare import compare_halo

            compare_halo(vae, cfg, rank, epilogue=args.mode == "epilogue")
            return
        if args.mode == "depth":
            from decode_compare import sweep_depth

            sweep_depth(vae, cfg, rank)
            return
        if args.mode == "decode":
            from decode_compare import replay

            replay(vae, cfg, rank)
            return
        cases = (
            [f"i2v-{i:02d}" for i in range(1, 11)]
            if args.mode.endswith("-all")
            else ["i2v-07"]
        )
        for case in cases:
            image = read_image(case)
            if args.mode.startswith("inspect"):
                zeros = image.new_zeros((*image.shape[:2], 80, *image.shape[-2:]))
                inspect_blocks(vae, torch.cat([image, zeros], dim=2), case, rank)
            else:
                compare(vae, image, case, rank, repeat=2)
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


if __name__ == "__main__":
    main()
