"""Regression tests for the 260412 LightX2V I2V checkpoint at shift 5."""

import torch
from sglang.multimodal_gen.runtime.models.registry import ModelRegistry
from sglang.multimodal_gen.configs.pipeline_configs.wan import Wan2_2_I2V_A14B_Config


def test_distilled_steps():
    cls, _ = ModelRegistry.resolve_model_cls("WanStepDistillScheduler")
    scheduler = cls(shift=3.0)
    scheduler.set_shift(5.0)
    grid = torch.linspace(1.0, 0.0, 1001)[[0, 250, 500, 750]]
    expected = 5 * grid / (1 + 4 * grid)
    for _ in range(2):
        scheduler.set_timesteps(4, device="cpu")
        torch.testing.assert_close(scheduler.timesteps, expected * 1000, atol=0, rtol=0)
        assert (scheduler.timesteps >= 900).tolist() == [True, True, False, False]
        rng = torch.Generator().manual_seed(42)
        x = torch.randn(1, 16, 4, 8, 8, generator=rng)
        for i, t in enumerate(scheduler.timesteps):
            v = torch.randn(x.shape, generator=rng).bfloat16()
            ref = x - expected[i] * v.float()
            if i < 3:
                ref = ref + expected[i + 1] * v.float()
            x = scheduler.step(v, t, x, return_dict=False)[0]
            assert torch.equal(x, ref)


def test_latent_precision():
    cfg = Wan2_2_I2V_A14B_Config()
    assert cfg.get_latent_dtype(torch.bfloat16) == torch.bfloat16
    cfg.scheduler_class_override = "WanStepDistillScheduler"
    assert cfg.get_latent_dtype(torch.bfloat16) == torch.float32


def test_fp8_meta_import():
    with torch.device("meta"):
        from sglang.kernels.ops.attention.fp8_fa_sm120.fused_prep import INVERSE_FP8_MAX
    assert INVERSE_FP8_MAX == (torch.ones((), dtype=torch.float32) / 448.0).item()
