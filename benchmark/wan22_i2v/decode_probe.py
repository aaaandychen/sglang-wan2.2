"""Four-rank Wan VAE replay. Supply a trusted final latent from this benchmark."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from sglang.multimodal_gen.runtime.distributed import parallel_state as ps
from sglang.multimodal_gen.runtime.loader.component_loaders.vae_loader import VAELoader
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import use_vae_fast_path
from sglang.multimodal_gen.runtime.pipelines_core.stages.decoding import DecodingStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.encode_while_decoding import (
    EncodeWhileDecoding,
)
from sglang.multimodal_gen.runtime.server_args.server_args import (
    prepare_server_args,
    set_global_server_args,
)
from sglang.multimodal_gen.runtime.utils.precision import resolve_decode_precision


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("latent", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--repeat", type=int, default=4)
    args = ap.parse_args()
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
        dtype = resolve_decode_precision(cfg, "vae", quality="lossless")
        assert dtype == torch.float32
        vae = vae.eval().to(device="cuda", dtype=dtype)
        stage = DecodingStage(vae)
        latent = torch.load(args.latent, map_location="cpu", weights_only=True).cuda()
        assert latent.shape == (1, 16, 21, 90, 160)
        assert vae._should_use_spatial_parallel_decode(latent)
        batch = SimpleNamespace(
            fps=16, num_frames=81, output_compression=50, x264_preset=None
        )
        args.output.mkdir(exist_ok=True, parents=True)
        host = (
            torch.empty((81, 720, 1280, 3), dtype=torch.uint8, pin_memory=True)
            if rank == 0
            else None
        )
        copy_stream = torch.cuda.Stream()
        modes = ["decode", "copy", "stream", "filter4"]
        with use_vae_fast_path(vae, True):
            for i in range(-1, args.repeat):
                shift = i % len(modes)
                for mode in (["stream"] if i == -1 else modes[shift:] + modes[:shift]):
                    key = "SGLANG_DIFFUSION_FFMPEG_FILTER_THREADS"
                    if mode == "filter4":
                        os.environ[key] = "4"
                    else:
                        os.environ.pop(key, None)
                    path = args.output / f"{i}-{mode}.mp4"
                    encoder = (
                        EncodeWhileDecoding(str(path), batch)
                        if rank == 0 and mode in ("stream", "filter4")
                        else None
                    )
                    count = 0
                    callbacks = []

                    def consume(frames):
                        nonlocal count
                        n = frames.shape[2]
                        callbacks.append(time.perf_counter() - start)
                        if encoder is not None:
                            encoder(frames)
                        else:
                            chunk = (
                                (frames[0] * 255)
                                .clamp_(0, 255)
                                .to(torch.uint8)
                                .permute(1, 2, 3, 0)
                                .contiguous()
                            )
                            copy_stream.wait_stream(torch.cuda.current_stream())
                            with torch.cuda.stream(copy_stream):
                                host[count : count + n].copy_(chunk, non_blocking=True)
                                chunk.record_stream(copy_stream)
                        count += n

                    torch.cuda.synchronize()
                    dist.barrier()
                    start = time.perf_counter()
                    try:
                        output = stage.decode(
                            latent,
                            cfg,
                            vae_dtype=dtype,
                            on_frames=(
                                consume if rank == 0 and mode != "decode" else None
                            ),
                        )
                        torch.cuda.synchronize()
                        gpu_done = time.perf_counter()
                        if encoder is not None:
                            assert encoder.finish() == [str(path)]
                        end = time.perf_counter()
                    except BaseException:
                        if encoder is not None:
                            encoder.abort()
                        raise
                    elapsed = torch.tensor([end - start], device="cuda")
                    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                    if rank == 0:
                        assert mode == "decode" or count == 81
                        meta = dict(
                            iteration=i,
                            mode=mode,
                            wall=elapsed.item(),
                            gpu=gpu_done - start,
                            tail=end - gpu_done,
                            callbacks=callbacks,
                            frames=count,
                        )
                        if encoder is not None:
                            meta["sha256"] = hashlib.sha256(
                                path.read_bytes()
                            ).hexdigest()
                        if mode == "copy":
                            frames = (
                                (output[0] * 255)
                                .clamp_(0, 255)
                                .to(torch.uint8)
                                .permute(1, 2, 3, 0)
                            )
                            assert torch.equal(frames.cpu(), host)
                        print("VAE", json.dumps(meta), flush=True)
                        with (args.output / "times.jsonl").open("a") as f:
                            print(json.dumps(meta), file=f)
                    del output
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


if __name__ == "__main__":
    main()
