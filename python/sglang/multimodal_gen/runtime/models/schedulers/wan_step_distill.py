# SPDX-License-Identifier: Apache-2.0
"""LightX2V step-distilled Wan I2V. Use the four-step weights with CFG off."""

from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
    FlowMatchEulerDiscreteSchedulerOutput,
)


class WanStepDistillScheduler(FlowMatchEulerDiscreteScheduler):
    def __init__(self, shift: float = 5.0, num_train_timesteps: int = 1000):
        super().__init__(
            num_train_timesteps=num_train_timesteps, shift=shift, use_uniform_sigmas=True
        )

    def step(self, model_output, timestep, sample, return_dict=True):
        # Keep the reference FP32 order: recover x0, then add noise at sigma_next.
        idx = 0 if self._step_index is None else self._step_index
        velocity = model_output.float()
        prev = sample.float() - self.sigmas[idx] * velocity
        if idx + 1 < len(self.timesteps):
            prev = prev + self.sigmas[idx + 1] * velocity
        self._step_index = idx + 1
        if not return_dict:
            return (prev,)
        return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=prev)


EntryClass = WanStepDistillScheduler
