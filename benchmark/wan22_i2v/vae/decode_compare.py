# SPDX-License-Identifier: Apache-2.0
"""Isolate the twelve slowest residual convolutions with fixed DiT outputs.

For the offline probe only. Never replace decoder parameters in the server.
"""

import json
import os
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from sglang.multimodal_gen.runtime.layers.parallel_conv import (
    SpatialParallelCausalConv3d,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import use_vae_fast_path
from sglang.multimodal_gen.runtime.pipelines_core.stages.decoding import DecodingStage


def cast_conv(forward, dtype, fp16_halo=False):
    def wrapped(*args, **kwargs):
        # Let the real halo exchange and cache update run. Return FP32 before
        # the residual path, including the cost of converting back in timing.
        with torch.autocast("cuda", dtype=dtype):
            result = forward(*args, fp16_halo=fp16_halo, **kwargs)
        if result.dtype != dtype:
            raise RuntimeError(f"Conv3d did not use {dtype}: {result.dtype}")
        return result.float()

    return wrapped


@contextmanager
def late_convs(vae, dtype, depth=2, fp16_halo=False):
    with ExitStack() as stack:
        if dtype != torch.float32:
            for block in vae.decoder.up_blocks[-depth:]:
                assert len(block.resnets) == 3
                for residual in block.resnets:
                    for conv in (residual.conv1, residual.conv2):
                        assert isinstance(conv, SpatialParallelCausalConv3d)
                        stack.enter_context(
                            patch.object(
                                conv,
                                "forward",
                                cast_conv(conv.forward, dtype, fp16_halo),
                            )
                        )
        yield


def decode_once(stage, cfg, latent, dtype, depth=2, *, fp16_halo=False, epilogue=False):
    from sglang.multimodal_gen.runtime.models.vaes.wanvae import use_wan_fp16_late_convs

    ctx = (
        use_wan_fp16_late_convs(stage.vae, depth)
        if epilogue
        else late_convs(stage.vae, dtype, depth, fp16_halo)
    )
    with ctx:
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = stage.decode(latent, cfg, vae_dtype=torch.float32)
        torch.cuda.synchronize()
        stats = torch.tensor(
            [
                (time.perf_counter() - start) * 1000,
                torch.cuda.max_memory_allocated() / 2**20,
            ],
            device=latent.device,
        )
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        assert result.shape == (1, 3, 81, 720, 1280)
        return result, stats.tolist()


def compare_pixels(ref, other):
    # Measure pre-codec errors. Do not treat an identical MP4 as proof of
    # equal floating-point outputs or average away the worst frame.
    err = (ref - other).abs()
    mse = err.square().mean(dim=(0, 1, 3, 4))
    if not torch.isfinite(mse).all().item():
        return dict(finite=False)
    diff8 = ((ref * 255).to(torch.uint8) != (other * 255).to(torch.uint8)).float()
    return dict(
        finite=True,
        max_abs=err.max().item(),
        rgb_mse=mse.mean().item(),
        worst_frame=int(mse.argmax()),
        worst_frame_mse=mse.max().item(),
        changed_byte_fraction=diff8.mean().item(),
    )


def replay(vae, cfg, rank):
    stage = DecodingStage(vae)
    dtypes = (torch.float32, torch.float16, torch.bfloat16)
    with use_vae_fast_path(vae, True):
        for sample in (7, 5, 10):
            path = Path(f"/exp/stage1/nvformal01/{sample - 1:02d}-i2v-{sample:02d}.pt")
            latent = torch.load(path, map_location="cpu", weights_only=True).cuda()
            assert latent.shape == (1, 16, 21, 90, 160)
            assert vae._should_use_spatial_parallel_decode(latent)
            if sample == 7:
                for dtype in dtypes:
                    decode_once(stage, cfg, latent, dtype)
            for turn in range(len(dtypes)):
                stats = {}
                saved = {}
                for dtype in dtypes[turn:] + dtypes[:turn]:
                    out, stats[dtype] = decode_once(stage, cfg, latent, dtype)
                    if rank == 0:
                        saved[dtype] = out.cpu()
                    del out
                if rank == 0:
                    ref = saved[torch.float32].cuda()
                    for dtype in dtypes:
                        err = (
                            compare_pixels(ref, saved[dtype].cuda())
                            if dtype != torch.float32
                            else {}
                        )
                        print(
                            "DECODE",
                            json.dumps(
                                dict(
                                    sample=sample,
                                    turn=turn,
                                    precision=str(dtype),
                                    decode_ms=stats[dtype][0],
                                    peak_mib=stats[dtype][1],
                                    **err,
                                ),
                                allow_nan=False,
                            ),
                            flush=True,
                        )
                    del ref
                dist.barrier()


def before_codec(vae, cfg, rank):
    """Replay both decoders on the exact same latent, up to the RGB24 encoder input."""
    from sglang.multimodal_gen.runtime.models.vaes.wanvae import (
        use_wan_fp16_late_convs,
    )

    if rank == 0:
        import lpips

        from stage1.quality import ssim

        metric = lpips.LPIPS(net="squeeze", verbose=False).eval().cuda()

    depth = int(os.environ.get("WAN_DECODE_DEPTH", "2"))
    stage = DecodingStage(vae)
    for sample in range(1, 11):
        path = Path(f"/exp/stage1/prefix01/{sample - 1:02d}-i2v-{sample:02d}.pt")
        latent = torch.load(path, map_location="cpu", weights_only=True).cuda()
        with use_vae_fast_path(vae, True):
            ref = stage.decode(latent, cfg, vae_dtype=torch.float32)
            with use_wan_fp16_late_convs(vae, depth):
                test = stage.decode(latent, cfg, vae_dtype=torch.float32)
        if rank == 0:
            assert ref.shape == test.shape == (1, 3, 81, 720, 1280)
            err = compare_pixels(ref, test)
            assert err["finite"]
            prev = torch.backends.cudnn.allow_tf32
            torch.backends.cudnn.allow_tf32 = False
            try:
                y = ref.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]
                stats = []
                for start in range(0, 81, 6):
                    a, b = [
                        (x[0, :, start : start + 6] * 255)
                        .clamp_(0, 255)
                        .to(torch.uint8)
                        .transpose(0, 1)
                        .contiguous()
                        .float()
                        / 255
                        for x in (ref, test)
                    ]
                    mse = (a - b).square().mean((1, 2, 3))
                    ss = ssim(
                        (a * y).sum(1, keepdim=True), (b * y).sum(1, keepdim=True)
                    )
                    dist_perceptual = metric(b, a, normalize=True).view(-1)
                    stats.append(torch.stack([mse, ss, dist_perceptual], dim=1))
                rows = torch.cat(stats)
                assert rows.shape == (81, 3) and torch.isfinite(rows).all()
                print(
                    "RGB24",
                    json.dumps(
                        dict(
                            sample=sample,
                            depth=depth,
                            **err,
                            uint8_psnr_db=-10
                            * rows[:, 0].mean().clamp_min(1e-12).log10().item(),
                            uint8_ssim_y=rows[:, 1].mean().item(),
                            uint8_lpips=rows[:, 2].mean().item(),
                            worst_lpips=rows[:, 2].max().item(),
                            worst_lpips_frame=rows[:, 2].argmax().item(),
                        )
                    ),
                    flush=True,
                )
            finally:
                torch.backends.cudnn.allow_tf32 = prev
        del ref, test
        dist.barrier()


def sweep_depth(vae, cfg, rank):
    # Same inputs and same FP32 reference for all three decoder variants.
    stage = DecodingStage(vae)
    depths = (2, 3, 4)
    with use_vae_fast_path(vae, True):
        for sample in (7, 5, 10):
            path = Path(f"/exp/stage1/nvformal01/{sample - 1:02d}-i2v-{sample:02d}.pt")
            latent = torch.load(path, map_location="cpu", weights_only=True).cuda()
            assert vae._should_use_spatial_parallel_decode(latent)
            ref, _ = decode_once(stage, cfg, latent, torch.float32)
            if sample == 7:
                for depth in depths:
                    decode_once(stage, cfg, latent, torch.float16, depth)
            for turn in range(len(depths)):
                for depth in depths[turn:] + depths[:turn]:
                    out, (ms, peak) = decode_once(
                        stage, cfg, latent, torch.float16, depth
                    )
                    if rank == 0:
                        err = compare_pixels(ref, out)
                        assert err["finite"]
                        print(
                            "DEPTH",
                            json.dumps(
                                dict(
                                    sample=sample,
                                    turn=turn,
                                    depth=depth,
                                    ms=ms,
                                    peak_mib=peak,
                                    **err,
                                ),
                                allow_nan=False,
                            ),
                            flush=True,
                        )
                    del out
            del ref


def compare_halo(vae, cfg, rank, *, epilogue=False):
    """Isolate the input cast or the promoted bias/residual epilogue."""
    stage = DecodingStage(vae)
    with use_vae_fast_path(vae, True):
        for sample in (7, 5, 10):
            path = Path(
                f"/exp/stage1/depthgroup01/{sample - 1:02d}-i2v-{sample:02d}.pt"
            )
            latent = torch.load(path, map_location="cpu", weights_only=True).cuda()
            assert vae._should_use_spatial_parallel_decode(latent)
            for turn in range(-1 if sample == 7 else 0, 4):
                timings = {}
                ref = None
                for fused in ((True, False) if turn % 2 else (False, True)):
                    result, timings[fused] = decode_once(
                        stage,
                        cfg,
                        latent,
                        torch.float16,
                        4,
                        fp16_halo=fused or epilogue,
                        epilogue=epilogue and fused,
                    )
                    if ref is None:
                        ref = result.cpu()
                    else:
                        delta = (result - ref.to(result.device)).abs().amax()
                        dist.all_reduce(delta, op=dist.ReduceOp.MAX)
                        if delta.item() != 0:
                            raise ValueError(
                                f"FP16 halo output mismatch: {delta.item()}"
                            )
                    del result
                if turn >= 0 and rank == 0:
                    print(
                        "EPILOGUE" if epilogue else "HALO",
                        json.dumps(
                            dict(
                                sample=sample,
                                turn=turn,
                                old_ms=timings[False][0],
                                new_ms=timings[True][0],
                                old_mib=timings[False][1],
                                new_mib=timings[True][1],
                                max_abs=delta.item(),
                            )
                        ),
                        flush=True,
                    )
