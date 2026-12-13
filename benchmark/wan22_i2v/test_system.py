"""Run in the benchmark container with CUDA_VISIBLE_DEVICES empty."""

from types import SimpleNamespace
import weakref

import pytest
import torch

from sglang.multimodal_gen.runtime.breakable_cuda_graph.capture_refs import (
    capture_refs_scope,
    retain_capture_inputs,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.text_encoding import (
    TextEncodingStage,
)


class FakeGroup:
    rank_in_group = 0

    def broadcast_tensor_dict(self, value):
        if self.rank_in_group == 0:
            self.sent = value
        else:
            assert value is None
        return self.sent


def test_leader_only():
    group = FakeGroup()
    data = (
        torch.ones(3, 5).t(),
        None,
        None,
        torch.ones(2, 3, dtype=torch.bool),
        [1, 3],
    )
    call = TextEncodingStage._broadcast_wan_conditioning
    original = call(group, lambda: data)
    group.rank_in_group = 1
    received = call(group, lambda: pytest.fail("peer encoded a prompt"))
    for actual in (original, received):
        torch.testing.assert_close(actual, data, rtol=0, atol=0)
        assert actual[0].is_contiguous()


def test_broadcast_failure():
    group = FakeGroup()
    call = TextEncodingStage._broadcast_wan_conditioning
    with pytest.raises(ZeroDivisionError):
        call(group, lambda: 1 / 0)
    group.rank_in_group = 1
    with pytest.raises(RuntimeError, match="leader"):
        call(group, lambda: None)


def test_reject_unsupported_config():
    assert TextEncodingStage._wan_text_group(SimpleNamespace()) is None
    with pytest.raises(ValueError, match="replicate"):
        TextEncodingStage._wan_text_group(
            SimpleNamespace(wan_rank0_text_encoder=True, pipeline_config=None)
        )


def test_capture_refs_follow_entry_lifetime():
    first, second = [], []
    high = torch.randn(3)
    ref = weakref.ref(high)
    with capture_refs_scope(first):
        retain_capture_inputs(high)
        with pytest.raises(ValueError), capture_refs_scope(second):
            retain_capture_inputs(torch.randn(4))
            raise ValueError("capture failed")
        retain_capture_inputs(torch.randn(5))
    del high
    retain_capture_inputs(torch.randn(6))
    assert ref() is not None
    assert [t.numel() for t in first] == [3, 5]
    assert [t.numel() for t in second] == [4]
    first.clear()
    assert ref() is None


def test_filter_pool_keeps_codec_options(monkeypatch):
    from sglang.multimodal_gen.runtime.entrypoints import utils

    env = "SGLANG_DIFFUSION_FFMPEG_FILTER_THREADS"
    monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(utils, "_resolve_ffmpeg_exe", lambda: "ffmpeg")
    params = dict(
        width=1280, height=720, fps=16, crf=25, x264_preset=None, wav_path=None
    )
    default = utils._cuda_video_ffmpeg_command("clip.mp4", **params)
    assert "-filter_threads" not in default
    monkeypatch.setenv(env, "4")
    limited = utils._cuda_video_ffmpeg_command("clip.mp4", **params)
    assert limited == [default[0], "-filter_threads", "4", *default[1:]]
    monkeypatch.setenv(env, "-3")
    with pytest.raises(ValueError):
        utils._cuda_video_ffmpeg_command("clip.mp4", **params)


def test_snapshot_preserves_cpu_dtype_and_restores_weights(monkeypatch):
    from sglang.multimodal_gen.runtime.managers.memory_managers import (
        component_residency_strategies as strategies,
    )

    # Emulate only the upload on CPU. Exercise the real snapshot and restore code.
    monkeypatch.setattr(
        strategies,
        "_module_to_local_device",
        lambda model, dtype: model.to(dtype=dtype),
    )
    monkeypatch.setattr(
        torch, "get_device_module", lambda: SimpleNamespace(synchronize=lambda: None)
    )
    module = torch.nn.Linear(5, 3).bfloat16()
    before = module.weight.detach().clone()
    use = SimpleNamespace(component_name="text_encoder", target_dtype=None)
    strategy = strategies.SnapshotOffloadStrategy(device_dtype=torch.float32)
    for _ in range(2):
        strategy.prepare_for_use(module, use, None)
        assert strategies.weight_snapshot(module)["weight"].dtype == torch.bfloat16
        assert module.weight.dtype == torch.float32
        assert torch.equal(module.weight, before.float())
        strategy.finish_use(module, use, None)
        assert module.weight.dtype == torch.bfloat16
        assert torch.equal(module.weight, before)
