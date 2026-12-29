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

"""Collect Editing Mini backbone outputs for DiffusionNFT from encoded inputs."""

import torch
from vllm_omni.diffusion.models.vidu_s3.dense_backbone import ViduS3DenseBackbone
from vllm_omni.diffusion.models.vidu_s3.utils import ViduS3EditingBackboneRequest


def _add_lora_delta(output, hidden, up):
    # Match the actor's separate BF16 projection and residual addition.
    output.add_(hidden @ up.T)


class ViduS3EditingRolloutBackbone(ViduS3DenseBackbone):
    """Retain the BF16 input that produced each chunk's committed editing KV."""

    def _prepare_loaded_backbone(self):
        # The rollout worker can switch adapters between clips, including
        # projections used to build the timestep and AdaLN lookup tables.
        self.to(self.device).eval().requires_grad_(False)

    def enable_rollout_lora(self):
        """Expose the single-device BF16 projections to the vLLM LoRA manager."""
        from vllm.model_executor.layers.linear import ReplicatedLinear

        for name, linear in tuple(self.named_modules()):
            if type(linear) is not torch.nn.Linear:
                continue
            with torch.device("meta"):
                replica = ReplicatedLinear(
                    linear.in_features,
                    linear.out_features,
                    bias=linear.bias is not None,
                    params_dtype=linear.weight.dtype,
                    prefix=f"transformer.{name}",
                    return_bias=False,
                    disable_tp=True,
                )
            replica._omni_lora_expand = _add_lora_delta
            replica.in_features = linear.in_features
            replica.out_features = linear.out_features
            replica.weight = linear.weight
            replica.bias = linear.bias
            self.set_submodule(name, replica)

    @torch.no_grad()
    def refresh_modulation(self):
        embeddings = tuple(
            self.timestep_embed(torch.tensor([time], device=self.device, dtype=self.dtype)) for time in self.timesteps
        )
        for block in self.vidu_blocks:
            x_modulation = torch.stack([torch.cat(block.x_adamod(t)) for t in embeddings])
            block.register_buffer("x_modulation", x_modulation, persistent=False)
            block.register_buffer("c_modulation", torch.cat(block.c_adamod(embeddings[0])), persistent=False)
        scale = torch.cat([1 + self.final_layer.adaln_modulation(t) for t in embeddings])
        self.final_layer.register_buffer("scale", scale, persistent=False)

    def editing_step(self, video, source, step, pos, cache, *, cache_sink, write, source_kv=None):
        output = super().editing_step(
            video, source, step, pos, cache, cache_sink=cache_sink, write=write, source_kv=source_kv
        )
        if write:
            self._final_step_input = video.detach()
        return output

    def sample_editing_clip(self, source, references, prompt, mask, seed):
        """Return clean video and its conditioning, preserving the batch dimension."""
        if source.ndim != 5 or source.shape[0] != 1 or source.shape[2] == 0:
            raise ValueError("Editing requires a single encoded source clip [1,C,F,H,W]")
        if prompt.ndim == 2:
            prompt = prompt.unsqueeze(0)
        if mask is None:
            mask = torch.ones(prompt.shape[:2], device=prompt.device, dtype=torch.bool)
        mask = mask.reshape(1, -1)
        if mask.shape != prompt.shape[:2]:
            raise ValueError("Prompt mask must match the prompt embedding sequence")
        self.refresh_modulation()
        frames = source.shape[2]
        clean, prefix = [], []
        try:
            for index in range(frames):
                req = ViduS3EditingBackboneRequest(
                    mode="prefill" if index == 0 else "decode",
                    source_latent=source,
                    reference_latents=references,
                    prompt=prompt,
                    prompt_mask=mask,
                    seed=seed,
                )
                output = self.infer(req)
                clean.append(output)
                if index + 1 < frames:
                    prefix.append(self._final_step_input.T.reshape_as(output))
        finally:
            self._final_step_input = None
            self.reset()
        clip = torch.cat(clean, dim=2)
        batch = dict(
            latents_clean=clip,
            vidu_prefix_last_step_inputs=torch.cat(prefix, dim=2) if prefix else clip[:, :, :0],
            vidu_source_latents=source,
            vidu_reference_latent=references[0],
            prompt_embeds=prompt,
            prompt_embeds_mask=mask,
        )
        if len(references) == 2:
            batch["vidu_second_reference_latent"] = references[1]
        return {key: value.detach().to("cpu", copy=True) for key, value in batch.items()}
