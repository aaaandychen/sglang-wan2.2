# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
"""
Wan video diffusion pipeline implementation.

This module contains an implementation of the Wan video diffusion pipeline
using the modular pipeline architecture.
"""

from sglang.multimodal_gen.configs.pipeline_configs.wan import (
    Wan2_2_I2V_A14B_Config,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_residency import (
    COMPONENT_OFFLOAD,
    RESIDENT,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_unipc_multistep import (
    FlowUniPCMultistepScheduler,
)
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import LoRAPipeline
from sglang.multimodal_gen.runtime.server_args import ServerArgs


class WanImageToVideoPipeline(LoRAPipeline, ComposedPipelineBase):
    pipeline_name = "WanImageToVideoPipeline"

    _required_config_modules = [
        "text_encoder",
        "tokenizer",
        "vae",
        "transformer",
        "scheduler",
        "image_encoder",
        "image_processor",
    ]

    def initialize_pipeline(self, server_args: ServerArgs):
        # SchedulerLoader already applied the checkpoint override and flow shift.
        if server_args.pipeline_config.scheduler_class_override == "WanStepDistillScheduler":
            return
        self.modules["scheduler"] = FlowUniPCMultistepScheduler(
            shift=server_args.pipeline_config.flow_shift
        )

    def create_pipeline_stages(self, server_args: ServerArgs):
        # With a resident low-noise expert, prefetching the full high-noise
        # expert during the image VAE can exhaust convolution workspace. Give
        # the encoder the next memory-intensive slot until its last use.
        protect_encode = (
            type(server_args.pipeline_config) is Wan2_2_I2V_A14B_Config
            and server_args.residency_mode("transformer") == COMPONENT_OFFLOAD
            and server_args.residency_mode("transformer_2") == RESIDENT
        )
        self.add_standard_ti2v_stages(
            image_vae_stage_kwargs={"memory_intensive": protect_encode}
        )


EntryClass = WanImageToVideoPipeline
