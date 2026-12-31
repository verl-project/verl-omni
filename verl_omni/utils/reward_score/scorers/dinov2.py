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

"""Image-level DINOv2 embeddings and explicit reference similarity."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from verl_omni.utils.reward_score.image_preference_utils import decoded_reward_image
from verl_omni.utils.reward_score.reward_utils import image_tensor_to_pil
from verl_omni.utils.reward_score.scorers.base import RewardScorer
from verl_omni.utils.reward_score.scorers.registry import register_scorer

if TYPE_CHECKING:
    from verl_omni.reward_loop.reward_model_executor import NativeRewardExecutor


@register_scorer("dinov2")
class DINOv2Scorer(RewardScorer):
    """Compare whole images using CLS cosine similarity, independent of edit success."""

    supports_cpu_offload = True

    def __init__(self, model_path: str = "facebook/dinov2-large", max_batch_size: int = 8):
        if isinstance(max_batch_size, bool) or not isinstance(max_batch_size, int) or max_batch_size < 1:
            raise ValueError("max_batch_size must be a positive integer")
        self.model_path = model_path
        self.max_batch_size = max_batch_size

    def load(self, device: Any) -> None:
        from transformers import AutoImageProcessor, Dinov2Model

        processor = AutoImageProcessor.from_pretrained(self.model_path)
        model = Dinov2Model.from_pretrained(self.model_path).eval().requires_grad_(False)
        self.model = model.to(device)
        self.device = torch.device(device)
        self.processor = processor

    @torch.inference_mode()
    def encode_batch(self, images: Sequence[Image.Image] | torch.Tensor | np.ndarray) -> torch.Tensor:
        """Return ordered, L2-normalized float32 CLS features [N, D] on the model device.

        Accept PIL images or unambiguous RGB batches (NCHW or NHWC). Arrays must be uint8.
        Tensors may also hold finite [0, 1] floats, rounded to the nearest 8-bit pixel.
        """
        model = self._require_weights()
        if isinstance(images, torch.Tensor | np.ndarray):
            if images.ndim != 4 or (images.shape[1], images.shape[-1]).count(3) != 1:
                raise ValueError("Expected unambiguous RGB images in NCHW or NHWC layout")
            if min(images.shape[1:]) < 1:
                raise ValueError("Image height and width must be positive")
            if isinstance(images, np.ndarray):
                if images.dtype != np.uint8:
                    raise TypeError("NumPy image batches must be uint8")
            elif images.dtype != torch.uint8 and not images.is_floating_point():
                raise TypeError("Image tensors must be uint8 or floating point")
        if len(images) == 0:
            return torch.empty((0, model.config.hidden_size), dtype=torch.float32, device=self.device)
        chunks = []
        for start in range(0, len(images), self.max_batch_size):
            batch = images[start : start + self.max_batch_size]
            if isinstance(batch, np.ndarray):
                if not batch.flags.writeable or min(batch.strides) < 0:
                    batch = batch.copy()
                batch = torch.from_numpy(batch)
            if isinstance(batch, torch.Tensor):
                if batch.shape[-1] == 3:
                    batch = batch.permute(0, 3, 1, 2)
                if batch.is_floating_point():
                    if not ((batch >= 0) & (batch <= 1)).all():
                        raise ValueError("Floating-point pixels must be finite and in [0, 1]")
                    batch = batch.float().mul(255).round().to(torch.uint8)
                pixels = self.processor(
                    images=batch, input_data_format="channels_first", return_tensors="pt"
                ).pixel_values
            else:
                rgb = [image.convert("RGB") for image in batch]
                pixels = self.processor(images=rgb, return_tensors="pt").pixel_values
            output = model(pixel_values=pixels.to(device=self.device, dtype=model.dtype))
            chunks.append(F.normalize(output.last_hidden_state[:, 0].float(), dim=-1))
        return torch.cat(chunks)

    def score_batch(self, batch: list[dict[str, Any]]) -> list[dict[str, Any] | Exception]:
        """Compare each decoded image with extra_info.reference_image (uint8 CHW)."""
        results: list[dict[str, Any] | Exception] = []
        images, indices = [], []
        for index, request in enumerate(batch):
            try:
                info = request.get("extra_info") or {}
                if info.get("reference_image") is None:
                    raise ValueError("DINOv2 requires extra_info.reference_image")
                reference = image_tensor_to_pil(info["reference_image"])
                candidate = decoded_reward_image(request["solution_image"], info, scorer="DINOv2")
            except Exception as error:
                results.append(error)
            else:
                images.extend((reference, candidate))
                indices.append(index)
                results.append({})
        if images:
            features = self.encode_batch(images)
            scores = (features[::2] * features[1::2]).sum(-1).clamp(-1, 1)
            for index, score in zip(indices, scores.tolist(), strict=True):
                results[index] = {"score": score}
        return results


async def compute_score_dinov2_batched(
    data_source: str,
    solution_image: torch.Tensor,
    ground_truth: str,
    extra_info: dict,
    reward_model: NativeRewardExecutor,
) -> dict:
    """Submit an image with its explicit reference to the native DINOv2 executor."""
    return await reward_model.score(
        {
            "data_source": data_source,
            "solution_image": solution_image,
            "ground_truth": ground_truth,
            "extra_info": extra_info,
        }
    )
