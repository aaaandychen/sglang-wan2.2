"""Run warm and timed Wan I2V requests in one SGLang process, without runtime patches."""

import argparse
import hashlib
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path


def main(*, expected_self_backend="fp8_fa_sm120"):
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", action="store_true")
    ap.add_argument("--step-trace", action="store_true")
    ap.add_argument("--final-latents", action="store_true")
    ap.add_argument("--stop-at", type=float, default=0.0, help="UTC Unix deadline for this run")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--cases", type=Path, default=Path("/cases"))
    ap.add_argument("--ids", default="i2v-07")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument(
        "--save-latents",
        action="store_true",
        help="Also export denoising latents for timed requests; adds D2H transfers.",
    )
    ap.add_argument(
        "--reference-pass",
        action="store_true",
        help="Save each case's reference video and latent before timing any requests.",
    )
    opts, argv = ap.parse_known_args()
    if opts.repeat < 1:
        ap.error("--repeat must be at least 1")
    out = opts.run_dir
    if Path("/exp") in out.resolve().parents and not Path("/exp/.wan22-results").is_file():
        ap.error("Use the wan22-i2v container created by setup.sh")
    out.mkdir(parents=True, exist_ok=True)
    if opts.step_trace:
        os.environ["SGLANG_WAN_STEP_TRACE"] = str(out)
    if opts.final_latents:
        os.environ["SGLANG_WAN_FINAL_LATENTS"] = str(out)
    cases = {
        c["id"]: c
        for c in map(json.loads, (opts.cases / "cases.jsonl").read_text().splitlines())
    }
    ids = opts.ids.split(",")
    if ids == ["all"]:
        ids = sorted(cases)
    (out / "cases.json").write_text(
        json.dumps([cases[key] for key in ids], ensure_ascii=False, indent=2)
    )
    for key in ids:
        c = cases[key]
        assert (
            hashlib.sha256((opts.cases / c["image_path"]).read_bytes()).hexdigest()
            == c["image_sha256"]
        )
    import torch
    from sglang.multimodal_gen.runtime.entrypoints.cli.generate import (
        add_multimodal_gen_generate_args,
        ServerArgs,
        DiffGenerator,
        _resolve_cli_sampling_params_cls,
        generate_request_id,
    )

    parser = add_multimodal_gen_generate_args(argparse.ArgumentParser())
    args, unknown = parser.parse_known_args(argv)
    server = ServerArgs.from_cli_args(args, unknown)
    cls = _resolve_cli_sampling_params_cls(server)
    params = cls.get_cli_args(args)
    cfg = {
        key: getattr(server, key, None)
        for key in (
            "dit_layerwise_offload",
            "dit_cpu_offload",
            "enable_torch_compile",
            "enable_breakable_cuda_graph",
            "disable_conditioning_cache",
            "tp_size",
            "ulysses_degree",
            "component_residency",
            "encoder_parallel",
            "wan_i2v_reuse_prefix",
            "wan_i2v_fp16_late_convs",
            "wan_rank0_text_encoder",
            "wan_t5_fp32_on_device",
            "component_quantizations",
            "component_attention_backend_roles",
        )
    }
    cfg["text_encoder_precisions"] = server.pipeline_config.text_encoder_precisions
    cfg["scheduler"] = server.pipeline_config.scheduler_class_override
    cfg["cfg_parallel_degree"] = server.cfg_parallel_degree
    if cfg["wan_i2v_fp16_late_convs"]:
        assert params.get("quality") == "high", "FP16 decode benchmark requires --quality high"
    cfg["ulysses_pipeline_groups"] = int(
        os.getenv("SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS", "-1")
    )
    if os.getenv("SGLANG_DIFFUSION_WAN_LOWBIT_ULYSSES") == "1":
        assert expected_self_backend == "sparge_sm120"
        assert cfg["ulysses_pipeline_groups"] == 5 and server.ulysses_degree == 4
        cfg["wan_lowbit_ulysses"] = True
    cfg["step_trace"] = opts.step_trace
    cfg["final_latents"] = opts.final_latents
    if opts.original:
        assert not cfg["scheduler"] and not cfg["component_quantizations"]
        assert server.cfg_parallel_degree == 2 and server.ulysses_degree == 2
    else:
        assert (
            cfg["component_attention_backend_roles"]["transformer"]["self"]
            == expected_self_backend
        )
        assert cfg["scheduler"] == "WanStepDistillScheduler"
    print("EFFECTIVE", cfg, flush=True)
    (out / "config.json").write_text(
        json.dumps(dict(argv=argv, effective=cfg), default=str, indent=2)
    )
    generator = DiffGenerator.from_pretrained(
        model_path=server.model_path, server_args=server, local_mode=True
    )
    try:
        warmups = ids if opts.reference_pass else ids[:1]
        durations = []
        for i, key in enumerate(warmups + ids * opts.repeat):
            if opts.stop_at and durations and time.time() + max(durations[-3:]) * 1.05 + 75 >= opts.stop_at:
                print("DEADLINE: pausing before next request", key, flush=True)
                break
            warmup = i < len(warmups)
            case = cases[key]
            name = f"{i:02d}-{key}"
            request = dict(params)
            request.update(
                {
                    k: case[k]
                    for k in ("prompt", "height", "width", "fps", "num_frames", "seed")
                }
            )
            request.update(
                image_path=str(opts.cases / case["image_path"]),
                request_id=generate_request_id(),
                save_output=True,
                output_path=str(out),
                output_file_name=name + ".mp4",
                return_trajectory_latents=(not opts.final_latents and (warmup or opts.save_latents)),
            )
            print("BEGIN", name, flush=True)
            marker = "wan_warmup" if warmup else "wan_request"
            with (
                torch.cuda.nvtx.range(f"{marker}/{name}")
                if server.enable_layerwise_nvtx_marker
                else nullcontext()
            ):
                start = time.perf_counter()
                result = generator.generate(sampling_params_kwargs=request)
                elapsed = time.perf_counter() - start
            durations.append(elapsed)
            if result is None:
                raise RuntimeError(f"Request failed: {name}")
            row = dict(
                name=name,
                warmup=warmup,
                wall=elapsed,
                stage_metrics=result.metrics,
                peak_mb=result.peak_memory_mb,
                path=result.output_file_path,
            )
            if opts.final_latents:
                # Only rank 0 writes. Match its output after the timed request returns.
                latent_path = out / (hashlib.sha256(str(result.metrics.get("request_id")).encode()).hexdigest() + ".pt")
                if not latent_path.exists():
                    candidates = [f for f in out.glob("*.pt") if len(f.stem)==64]
                    if len(candidates) == 1:
                        latent_path = candidates[0]
                if latent_path.exists():
                    latent_path.rename(out / (name + ".pt"))
                else:
                    print("Missing latent", name)
            if (
                request["return_trajectory_latents"]
                and result.trajectory_latents is None
            ):
                raise RuntimeError("No latent trajectory returned")
            if result.trajectory_latents is not None:
                x = result.trajectory_latents[:, -1].cpu().clone()
                row["timesteps"] = result.trajectory_timesteps.tolist()
                assert (
                    x.shape == (1, 16, 21, 90, 160)
                    and x.dtype == torch.float32
                    and torch.isfinite(x).all()
                )
                if not opts.original:
                    torch.testing.assert_close(
                        result.trajectory_timesteps.cpu().flatten().float(),
                    torch.tensor([1000.0, 937.5, 833.3333129882812, 625.0]),
                    rtol=0,
                    atol=0,
                )
                torch.save(x, out / (name + ".pt"))
            with (out / "times.jsonl").open("a") as f:
                print(json.dumps(row, default=str), file=f)
            print(
                "FINISHED",
                {k: v for k, v in row.items() if k != "stage_metrics"},
                flush=True,
            )
            del result
    finally:
        generator.shutdown()


if __name__ == "__main__":
    main()
