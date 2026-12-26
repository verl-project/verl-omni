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

"""LTX-2.3 vLLM-Omni rollout adapter for DiffusionART."""

from __future__ import annotations

import math
from typing import Any

import torch
from vllm_omni.diffusion.models.ltx2.ltx2_denoise import LTXPhaseResult
from vllm_omni.diffusion.request import OmniDiffusionRequest

from verl_omni.pipelines.ltx2_flow_grpo.common import LTX_NEUTRAL_GUIDANCE, normalize_ltx_output_type
from verl_omni.pipelines.ltx2_flow_grpo.vllm_omni_rollout_adapter import LTX23PipelineWithLogProb
from verl_omni.pipelines.model_base import VllmOmniPipelineBase

__all__ = ["LTX23DiffusionARTPipeline"]


@VllmOmniPipelineBase.register("LTX2Pipeline", algorithm="diffusion_art")
class LTX23DiffusionARTPipeline(LTX23PipelineWithLogProb):
    """Deterministic LTX-2.3 text-to-audio-video rollout that keeps every visited joint state.

    DiffusionART regresses the velocity at the states an ODE rollout visited, so every step runs at noise
    level 0 and is recorded: ``all_latents`` holds the ``T + 1`` fp32 ``[video | audio]`` states (the last one
    is the clean endpoint), ``all_timesteps`` the schedule and ``video_seq_len`` the split position. No
    log-probabilities are computed; the old-policy velocity at each state is recomputed by the actor's ``old``
    LoRA adapter. A request for a non-zero noise level or log-probs is rejected.

    Guidance: the sampler applies an explicit ``guidance_scale`` (``0.0`` included) to both modalities, so a
    different ``video_cfg_scale`` / ``audio_cfg_scale`` next to it is rejected; without it the two scales are
    used as given and default to 1. STG, modality and rescale guidance default to off instead of the official
    LTX-2.3 values. The training forward reproduces CFG only, so the applied CFG scales are published as
    ``cfg_scales`` exactly when everything else is off; a sampler with other guidance (validation) still runs,
    but its rollouts cannot be trained on.
    """

    def _configure_flow_grpo(self, req: OmniDiffusionRequest) -> None:
        req.sampling_params.output_type = normalize_ltx_output_type(req.sampling_params.output_type)
        extra_args = dict(req.sampling_params.extra_args or {})
        task = extra_args.get("task")
        if task not in (None, "t2va"):
            raise NotImplementedError(f"LTX-2.3 DiffusionART supports text-to-audio-video only, got task={task!r}.")
        noise_level, logprobs = extra_args.get("noise_level"), extra_args.get("logprobs")
        if float(noise_level or 0.0) != 0.0 or logprobs:
            raise ValueError(
                "DiffusionART rolls out a deterministic ODE without log-probs; got "
                f"noise_level={noise_level}, logprobs={logprobs} (set actor_rollout_ref.rollout.algo.noise_level=0.0 "
                "and actor_rollout_ref.rollout.calculate_log_probs=False)."
            )
        # As the sampler resolves it: a provided guidance_scale replaces both modality scales.
        common_scale = req.sampling_params.guidance_scale if req.sampling_params.guidance_scale_provided else None
        for key in ("video_cfg_scale", "audio_cfg_scale"):
            configured = extra_args.get(key)
            if common_scale is None:
                extra_args[key] = 1.0 if configured is None else float(configured)
            elif configured is None or math.isclose(float(configured), float(common_scale)):
                extra_args[key] = float(common_scale)
            else:
                raise ValueError(
                    f"LTX-2.3 applies guidance_scale={common_scale} to both modalities, which conflicts with "
                    f"{key}={configured}. Leave actor_rollout_ref.rollout.pipeline.guidance_scale unset to use "
                    "per-modality CFG scales, or set both to the same value."
                )
            # The sampler compares the scale with 1 in float64 to pick the negative context; training reads float32.
            if not math.isclose(extra_args[key], 1.0) and torch.tensor(extra_args[key]).item() == 1.0:
                raise ValueError(f"{key}={extra_args[key]} is not 1 but rounds to 1 in float32; set it to 1.0.")
        for key, neutral in LTX_NEUTRAL_GUIDANCE.items():
            if extra_args.get(key) is None:
                extra_args[key] = neutral
        req.sampling_params.extra_args = extra_args
        cfg_only = all(math.isclose(float(extra_args[key]), neutral) for key, neutral in LTX_NEUTRAL_GUIDANCE.items())
        self._art_cfg_scales = (
            (float(extra_args["video_cfg_scale"]), float(extra_args["audio_cfg_scale"])) if cfg_only else None
        )
        # Read by the parent's per-step scheduler call: every step is a recorded Euler step without log-probs.
        self._flow_grpo_noise_level = 0.0
        self._flow_grpo_sde_type = "sde"
        self._flow_grpo_logprobs = False
        self._flow_grpo_task = task

    def _select_sde_steps(self, num_steps: int, device: torch.device) -> list[int]:
        del device
        return list(range(num_steps))

    def run_phase(self, *args: Any, **kwargs: Any) -> LTXPhaseResult:
        """Record the ODE and keep it as one ``(B, T + 1, ...)`` state sequence ending at the clean endpoint."""
        result = super().run_phase(*args, **kwargs)
        trajectory = self._flow_grpo_trajectory
        endpoint = trajectory.pop("all_next_latents")[:, -1:]
        trajectory["all_latents"] = torch.cat([trajectory["all_latents"], endpoint], dim=1)
        return result

    def _training_fields(self) -> dict[str, Any]:
        video_seq_len = self._flow_grpo_trajectory["video_seq_len"]
        fields = {"video_seq_len": video_seq_len}
        if self._art_cfg_scales is not None:
            fields["cfg_scales"] = torch.tensor(self._art_cfg_scales).expand(len(video_seq_len), 2)
        return fields
