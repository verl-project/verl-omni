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

"""Differentiable velocity prediction for Vidu S3 Editing Mini clips."""

from pathlib import Path

import torch
from torch import Tensor
from transformers import PretrainedConfig
from vllm_omni.diffusion.models.vidu_s3.dense_backbone import EditingPositions, ViduS3DenseBackbone
from vllm_omni.diffusion.models.vidu_s3.kernels.rope import temporal_rotary, video_rotary
from vllm_omni.diffusion.models.vidu_s3.weights import ViduS3Checkpoint, validate_export

from verl_omni.pipelines.non_diffusers_model_base import NonDiffusersModelBase


class ViduS3EditingActor(ViduS3DenseBackbone, NonDiffusersModelBase):
    """Predict Editing Mini velocities with live timestep and reference conditioning."""

    _supports_gradient_checkpointing = True
    _no_split_modules = ["DenseBlock"]

    @classmethod
    def can_generate(cls) -> bool:
        """Diffusion velocity actors do not use Transformers token generation."""
        return False

    @classmethod
    def from_pretrained(
        cls, model_path: str | Path, torch_dtype: torch.dtype = torch.bfloat16, *, device: str | torch.device = "cpu"
    ) -> "ViduS3EditingActor":
        """Load only the BF16 Editing Mini backbone from a local Vidu S3 snapshot."""
        checkpoint = ViduS3Checkpoint.from_snapshot(
            Path(model_path), "editing-mini", backbone_precision="bf16", validate=False
        )
        validate_export(checkpoint.backbone, "editing", "mini", precision="bf16")
        actor = cls(path=checkpoint.backbone, task="editing", dtype=torch_dtype, gemm_backend="bf16", device=device)
        actor.config = PretrainedConfig.from_json_file(checkpoint.backbone / "config.json")
        actor.config.tie_word_embeddings = False
        return actor

    def _prepare_loaded_backbone(self) -> None:
        # Keep timestep_embed and per-layer AdaLN projections live for PEFT.
        self.to(self.device).requires_grad_(False)

    @staticmethod
    def _prefill(block, reference, caption, rope, segment, zero):
        return block.prefill_editing_modulated(
            reference, caption, rope, segment, block.x_adamod(zero), block.c_adamod(zero)
        )

    @staticmethod
    def _predict(block, target, source, condition, history, pos, time, zero, sink):
        return block.forward_editing_modulated(
            target, source, condition, history, pos, block.x_adamod(time), block.x_adamod(zero), cache_sink=sink
        )

    def _embed_prompt(self, prompt: Tensor, prompt_mask: Tensor | None, device: torch.device) -> Tensor:
        if prompt.ndim == 3 and prompt.shape[0] == 1:
            prompt = prompt[0]
        if prompt.ndim != 2 or prompt.shape[-1] != self.c_embed.y_proj.in_features:
            raise ValueError("prompt must contain [T,text_dim] embeddings")
        if prompt_mask is not None:
            if prompt_mask.numel() != len(prompt):
                raise ValueError("prompt_mask must have one entry per prompt token")
            prompt = prompt[prompt_mask.reshape(-1).to(device=prompt.device, dtype=torch.bool)]
        if not 0 < len(prompt) <= len(self.c_embed.y_embedding):
            raise ValueError("prompt length exceeds the checkpoint's caption capacity or is empty")
        return self.c_embed(prompt.to(device=device, dtype=self.dtype))

    def _validate_clip(
        self,
        noisy_latent: Tensor,
        source_latents: Tensor,
        reference_latents: tuple[Tensor, ...],
        prefix_last_step_inputs: Tensor,
    ) -> int:
        """Return the number of chunks implied by the rollout history."""
        if noisy_latent.ndim != 5 or noisy_latent.shape[:2] != (1, self.patch_embed[0].in_features):
            raise ValueError("noisy_latent must contain a [1,C,F,H,W] clip")
        _, channels, frames, h, w = noisy_latent.shape

        def valid_video(x):
            return x.ndim == 5 and x.shape[:2] == (1, channels) and x.shape[-2:] == (h, w)

        if not valid_video(prefix_last_step_inputs) or not valid_video(source_latents):
            raise ValueError("prefix and source latents must match target channels and spatial shape")
        chunks = prefix_last_step_inputs.shape[2] + 1
        if frames not in (1, chunks):
            raise ValueError("Supply the final target alone or one target for every chunk in the clip")
        if source_latents.shape[2] not in (1, chunks):
            raise ValueError("supply one source frame or one for each prefix and target chunk")
        if not 1 <= len(reference_latents) <= 2 or any(
            x.ndim != 5 or x.shape[:3] != (1, channels, 1) for x in reference_latents
        ):
            raise ValueError("Editing needs one or two [1,C,1,H,W] references")
        return chunks

    def forward(
        self,
        *,
        noisy_latent: Tensor,
        timestep: Tensor,
        source_latents: Tensor,
        reference_latents: tuple[Tensor, ...],
        prompt: Tensor,
        prefix_last_step_inputs: Tensor,
        prompt_mask: Tensor | None = None,
    ) -> Tensor:
        """Predict float32 [1,C,F,H,W] velocities for a whole clip or just its final chunk."""
        chunks = self._validate_clip(noisy_latent, source_latents, reference_latents, prefix_last_step_inputs)
        _, channels, frames, h, w = noisy_latent.shape
        device = self.patch_embed[0].weight.device

        def tokens(x):
            return x.flatten(1).T.to(device=device, dtype=self.dtype)

        caption = self._embed_prompt(prompt, prompt_mask, device)
        if timestep.numel() != 1:
            raise ValueError("one scalar timestep is required per clip")
        zero = self.timestep_embed(torch.zeros(1, device=device, dtype=self.dtype))
        time = self.timestep_embed(timestep.reshape(1).to(device=device, dtype=self.dtype))
        head_dim = self.patch_embed[0].out_features // self.num_heads
        grids = [tuple(x.shape[2:]) for x in reference_latents]
        rope = video_rotary(grids, 0, head_dim, device, mode="pow", pinned=len(grids) > 1)
        ref_segment = temporal_rotary(2, 1, head_dim, device, mode="pow", dtype=self.dtype)
        references = [tokens(x[0, :, 0]) for x in reference_latents]
        reference = self.patch_embed(references[0] if len(references) == 1 else torch.cat(references))
        conditions = []
        for block in self.vidu_blocks:
            reference, caption, condition = self._checkpointed_call(
                block, self._prefill, block, reference, caption, rope, ref_segment, zero
            )
            conditions.append(condition)

        history = []
        source_segment = temporal_rotary(1, 1, head_dim, device, mode="pow", dtype=self.dtype)
        prefix_time = self.timestep_embed(time.new_tensor([self.timesteps[1]])) if chunks > 1 else None
        scale = 1 + self.final_layer.adaln_modulation(time)
        velocities = []

        def run_chunk(latent, source, pos, embedding, sink):
            hidden = self.patch_embed(tokens(latent).contiguous())
            current = []
            for j, block in enumerate(self.vidu_blocks):
                hidden, source, kv, _ = self._checkpointed_call(
                    block,
                    self._predict,
                    block,
                    hidden,
                    source,
                    conditions[j],
                    [past[j] for past in history],
                    pos,
                    embedding,
                    zero,
                    sink,
                )
                current.append(kv)
            return hidden, current

        for i in range(chunks):
            source = self.patch_embed(tokens(source_latents[0, :, 0 if source_latents.shape[2] == 1 else i]))
            sinks = min(self.sink_chunks, len(history))
            pos = EditingPositions(
                video_rotary([(1, h, w)], len(history), head_dim, device, mode="pow"),
                video_rotary([(len(history) - sinks, h, w)], sinks, head_dim, device, mode="pow"),
                source_segment,
                sinks,
            )
            sink = i < self.sink_chunks
            if frames == chunks or i == chunks - 1:
                target = noisy_latent[0, :, i if frames == chunks else 0]
                hidden, _ = run_chunk(target, source, pos, time, sink)
                velocity = self.final_layer.linear(self.final_layer.norm(hidden) * scale).float()
                velocities.append(velocity.T.reshape(1, channels, 1, h, w))
            if i + 1 < chunks:
                # Only the rollout's final Euler input may extend the differentiable history.
                _, current = run_chunk(prefix_last_step_inputs[0, :, i], source, pos, prefix_time, sink)
                history.append(current)
                if len(history) > self.sink_chunks + self.window_chunks:
                    history = history[: self.sink_chunks] + history[-self.window_chunks :]
        return torch.cat(velocities, dim=2).contiguous()
