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

"""CLIPScore as one batch-native deployment."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import torch
from verl.utils.distributed.device import get_device_name, get_torch_device

from verl_omni.utils.reward_score import clipscore_reward
from verl_omni.utils.reward_score.image_preference_utils import decoded_reward_image
from verl_omni.utils.reward_score.scorers.base import RewardScorer
from verl_omni.utils.reward_score.scorers.registry import register_scorer

if TYPE_CHECKING:
    from verl_omni.reward_loop.reward_model_executor import NativeRewardExecutor


@register_scorer("clipscore")
class CLIPScoreScorer(RewardScorer):
    """Reuse the legacy CLIPScore encoder, clamp, and scale."""

    supports_cpu_offload = True

    def __init__(
        self,
        model_path: str = clipscore_reward.CLIPSCORE_MODEL_PATH,
        dtype: str | torch.dtype = torch.float32,
        max_batch_size: int = clipscore_reward._MAX_BATCH_SIZE,
    ):
        self.model_path = model_path
        self.dtype = getattr(torch, dtype, None) if isinstance(dtype, str) else dtype
        if not isinstance(self.dtype, torch.dtype):
            raise ValueError(f"Unsupported CLIPScore dtype: {dtype!r}")
        self.max_batch_size = max_batch_size
        self._inferencer = None

    def load(self, device: Any) -> None:
        self.device = torch.device(device)
        self._inferencer = clipscore_reward.CLIPScoreInferencer(self.device, self.dtype, self.model_path)
        self.model = self._inferencer.model

    def _forward(self, prompts, images):
        if self._inferencer is None:
            raise RuntimeError("CLIPScoreScorer has no weights; load(device) must run first")
        device_name = get_device_name()
        context = (
            get_torch_device().device(self.device)
            if self.device.type == device_name and device_name != "cpu"
            else nullcontext()
        )
        with context:
            return self._inferencer.infer(prompts, images)

    def score_batch(self, batch: list[dict[str, Any]]) -> list[dict[str, Any] | Exception]:
        return self.score_with_encoder(batch, self._forward)

    @staticmethod
    def score_with_encoder(
        batch: list[dict[str, Any]], infer: Callable[[list[str], list], dict[str, torch.Tensor]]
    ) -> list[dict[str, Any] | Exception]:
        """Apply the same media checks and scaling to local and sharded CLIP features."""
        results: list[dict[str, Any] | Exception] = [None] * len(batch)
        prompts, images, scales, indices = [], [], [], []
        for index, request in enumerate(batch):
            try:
                image = decoded_reward_image(
                    request.get("solution_image"), request.get("extra_info"), scorer="CLIPScore"
                )
                scale = float(request.get("scale_factor", 2.5))
                prompt = request.get("ground_truth")
                if prompt is None:
                    prompt = ""
                if not isinstance(prompt, str):
                    raise TypeError(f"Expected a string ground_truth, got {type(prompt).__name__}")
            except Exception as error:
                results[index] = error
            else:
                images.append(image)
                prompts.append(prompt)
                scales.append(scale)
                indices.append(index)
        if not indices:
            return results

        output = infer(prompts, images)
        scores = clipscore_reward.pairwise_clipscore(
            output["text_embeddings"], output["image_embeddings"], scale_factor=1.0
        )
        values = scores * scores.new_tensor(scales)
        for index, score in zip(indices, values.tolist(), strict=True):
            results[index] = {"score": score, "clipscore_raw": score}
        return results

    def close(self) -> None:
        super().close()
        self._inferencer = None


async def compute_score_clipscore_batched(
    data_source: str,
    solution_image: torch.Tensor,
    ground_truth: str,
    extra_info: dict,
    reward_model: NativeRewardExecutor,
    scale_factor: float = 2.5,
) -> dict:
    """Submit one image to the named CLIPScore deployment."""
    return await reward_model.score(
        {
            "data_source": data_source,
            "solution_image": solution_image,
            "ground_truth": ground_truth,
            "extra_info": extra_info,
            "scale_factor": scale_factor,
        }
    )
