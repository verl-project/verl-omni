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

"""BooGu's HPSv2.1 cosine reward as one batch-native deployment."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import torch
from verl.utils.distributed.device import get_device_name, get_torch_device

from verl_omni.utils.reward_score import hpsv2_reward
from verl_omni.utils.reward_score.image_preference_utils import decoded_reward_image
from verl_omni.utils.reward_score.scorers.base import RewardScorer
from verl_omni.utils.reward_score.scorers.registry import register_scorer

if TYPE_CHECKING:
    from verl_omni.reward_loop.reward_model_executor import NativeRewardExecutor


@register_scorer("hpsv2")
class HPSv2Scorer(RewardScorer):
    """Reuse the OpenCLIP encoder and the cosine from BooGu's PreferenceMix."""

    supports_cpu_offload = True

    def __init__(self, model_path: str, pretrained_path: str, max_batch_size: int = 16):
        self.model_path = model_path
        self.pretrained_path = pretrained_path
        self.max_batch_size = max_batch_size
        self._inferencer = None

    def load(self, device: Any) -> None:
        self.device = torch.device(device)
        self._inferencer = hpsv2_reward._HPSv2Scorer(self.pretrained_path, self.model_path, self.device)
        self.model = self._inferencer.model

    def score_batch(self, batch: list[dict[str, Any]]) -> list[dict[str, Any] | Exception]:
        results: list[dict[str, Any] | Exception] = [None] * len(batch)
        prompts, images, indices = [], [], []
        for index, request in enumerate(batch):
            try:
                image = decoded_reward_image(request.get("solution_image"), request.get("extra_info"), scorer="HPSv2")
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
                indices.append(index)
        if not indices:
            return results

        if self._inferencer is None:
            raise RuntimeError("HPSv2Scorer has no weights; load(device) must run first")
        device_name = get_device_name()
        context = (
            get_torch_device().device(self.device)
            if self.device.type == device_name and device_name != "cpu"
            else nullcontext()
        )
        with context:
            output = self._inferencer.infer(images, prompts)
        scores = torch.nn.functional.cosine_similarity(
            output["text_embeddings"].float(), output["image_embeddings"].float(), dim=-1
        )
        for index, score in zip(indices, scores.tolist(), strict=True):
            results[index] = {"score": score, "hpsv2_raw": score}
        return results

    def close(self) -> None:
        super().close()
        self._inferencer = None


async def compute_score_hpsv2_batched(
    data_source: str,
    solution_image: torch.Tensor,
    ground_truth: str,
    extra_info: dict,
    reward_model: NativeRewardExecutor,
) -> dict:
    """Submit one image to the named HPSv2.1 deployment."""
    return await reward_model.score(
        {
            "data_source": data_source,
            "solution_image": solution_image,
            "ground_truth": ground_truth,
            "extra_info": extra_info,
        }
    )
