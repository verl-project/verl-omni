# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SDE scheduler that a diffusers pipeline's own denoise loop drives.

A diffusers ``__call__`` advances with ``latents = self.scheduler.step(noise_pred, t, latents,
return_dict=False)[0]``. With this class as ``pipe.scheduler`` that loop becomes a FlowGRPO /
DanceGRPO rollout: inside a row's SDE window the step injects noise with
:class:`FlowMatchSDEDiscreteScheduler` and records the transition and its log-prob; outside it the
step is the deterministic (noise level 0) update the native rollout adapters use.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteSchedulerOutput

from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler

__all__ = ["RolloutState", "TrajectoryScheduler"]


@dataclass
class RolloutState:
    """Settings of one rollout ``__call__`` and the trajectory :class:`TrajectoryScheduler` records.

    Attributes:
        noise_level: SDE noise level inside a row's window (0 outside it).
        sde_type: ``sde``, ``cps`` or ``dance_sde``.
        logprobs: Whether to compute per-step log-probs.
        generator: Per-row generators for the SDE noise and the window draw.
        sample_windows: ``(num_timesteps, batch_size) -> [(start, end)] * batch_size``. Called at the first
            step, after the pipeline has drawn its initial latents, the generator order of the native adapters.
        x0_at_last_step: Hand the last step's clean-latent prediction back instead of the final latents, so
            the pipeline decodes ``x0`` (the DanceGRPO preview).
        windows: Sampled ``[start, end)`` step window per row.
        records: Per row, ``(timestep, sample, prev_sample, log_prob)`` of each in-window step.
        last_x0: Clean-latent prediction of the last step, fp32.
        final_latents: Latents after the last step, fp32.
        steps_taken: Number of ``step`` calls.
        pipeline_dtype: Dtype of the latents the pipeline started with.
    """

    noise_level: float
    sde_type: str
    logprobs: bool
    generator: torch.Generator | list[torch.Generator] | None
    sample_windows: Callable[[int, int], list[tuple[int, int]]]
    x0_at_last_step: bool = False
    windows: list[tuple[int, int]] | None = None
    records: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]]] = field(
        default_factory=list
    )
    last_x0: torch.Tensor | None = None
    final_latents: torch.Tensor | None = None
    steps_taken: int = 0
    pipeline_dtype: torch.dtype | None = None


class TrajectoryScheduler(FlowMatchSDEDiscreteScheduler):
    """Drop-in ``pipe.scheduler`` that records a FlowGRPO trajectory while the pipeline's loop runs.

    Between steps it hands fp32 latents back, as the native adapters keep them. FLUX and Qwen-Image build
    the transformer timestep as ``t.to(latents.dtype)`` before dividing by 1000, so bf16 latents would round
    ``t`` on the 0-1000 scale (750 -> 752) where the trainer rounds ``t / 1000``. At the last step it hands
    back the pipeline's own dtype for the decode. Outside a rollout it is the plain Euler step.
    """

    rollout: RolloutState | None = None

    def begin_rollout(self, state: RolloutState) -> None:
        """Record the next ``__call__`` into ``state``."""
        self.rollout = state

    def end_rollout(self) -> RolloutState:
        """Stop recording and return the state of the rollout that ran.

        Raises:
            RuntimeError: If no rollout was begun.
        """
        state, self.rollout = self.rollout, None
        if state is None:
            raise RuntimeError("end_rollout called without begin_rollout")
        return state

    def step(
        self,
        model_output: torch.Tensor,
        timestep: float | torch.Tensor,
        sample: torch.Tensor,
        *args: Any,
        return_dict: bool = True,
        **kwargs: Any,
    ) -> FlowMatchEulerDiscreteSchedulerOutput | tuple:
        """Advance one step with the diffusers ``step`` signature, recording in-window transitions.

        Args:
            model_output: Guided velocity prediction, shaped like ``sample``.
            timestep: Current timestep on the 0-1000 scale.
            sample: Current latents ``(B, ...)``.
            return_dict: Return a scheduler output instead of a tuple.

        Returns:
            The next latents, fp32 between steps and the pipeline's dtype after the last one.
        """
        state = self.rollout
        if state is None:
            return FlowMatchEulerDiscreteScheduler.step(
                self, model_output, timestep, sample, *args, return_dict=return_dict, **kwargs
            )
        if kwargs.get("per_token_timesteps") is not None:
            raise NotImplementedError("per_token_timesteps is not supported by the rollout scheduler.")
        if self.step_index is None:
            self._init_step_index(timestep)
        index = self.step_index
        if state.pipeline_dtype is None:
            state.pipeline_dtype = sample.dtype
        current = sample.float()
        active = self._active_rows(state, current.shape[0], model_output.shape[0])
        model_output = model_output.float()
        prev_sample, log_prob, _, _ = super().step(
            model_output,
            timestep,
            current,
            generator=state.generator,
            noise_level=self._noise_level(state, active, current),
            sde_type=state.sde_type,
            return_logprobs=state.logprobs and any(active),
            return_dict=False,
        )
        self._record(state, active, timestep, current, prev_sample, log_prob)
        sigma = self.sigmas[index].to(device=current.device, dtype=torch.float32)
        state.last_x0 = current - sigma * model_output
        state.final_latents = prev_sample
        state.steps_taken += 1
        next_latents = self._hand_back(state, index, prev_sample)
        if not return_dict:
            return (next_latents,)
        return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=next_latents)

    def _active_rows(self, state: RolloutState, batch_size: int, output_batch_size: int) -> list[bool]:
        if output_batch_size != batch_size:
            raise ValueError(f"noise_pred batch {output_batch_size} != latents batch {batch_size}")
        if state.windows is None:
            state.windows = state.sample_windows(len(self.timesteps), batch_size)
            if len(state.windows) != batch_size:
                raise ValueError(f"Expected {batch_size} SDE windows, got {len(state.windows)}.")
            state.records = [[] for _ in range(batch_size)]
        return [start <= self.step_index < end for start, end in state.windows]

    @staticmethod
    def _noise_level(state: RolloutState, active: list[bool], current: torch.Tensor) -> float | torch.Tensor:
        levels = [float(state.noise_level) if on else 0.0 for on in active]
        if all(level == levels[0] for level in levels):
            return levels[0]
        view = (len(levels), *([1] * (current.ndim - 1)))
        return torch.tensor(levels, device=current.device, dtype=torch.float32).view(view)

    @staticmethod
    def _record(
        state: RolloutState,
        active: list[bool],
        timestep: float | torch.Tensor,
        current: torch.Tensor,
        prev_sample: torch.Tensor,
        log_prob: torch.Tensor | None,
    ) -> None:
        t = timestep if isinstance(timestep, torch.Tensor) else torch.tensor(timestep, dtype=torch.float32)
        for row, on in enumerate(active):
            if not on:
                continue
            row_log_prob = None if log_prob is None else log_prob[row].detach().float().clone()
            state.records[row].append(
                (
                    t.detach().float().clone(),
                    current[row].detach().clone(),
                    prev_sample[row].detach().clone(),
                    row_log_prob,
                )
            )

    def _hand_back(self, state: RolloutState, index: int, prev_sample: torch.Tensor) -> torch.Tensor:
        if index < len(self.timesteps) - 1:
            return prev_sample
        final = state.last_x0 if state.x0_at_last_step else prev_sample
        return final.to(state.pipeline_dtype)
