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

"""BooGu image preference reward with executor-owned microbatching."""

from contextlib import nullcontext
from typing import Any

import torch
from verl.utils.device import get_device_name, get_torch_device

from verl_omni.utils.reward_score.image_preference_utils import decoded_reward_image
from verl_omni.utils.reward_score.preference_mix_reward import (
    CLIPSCORE_MODEL_PATH,
    PICKSCORE_MODEL_PATH,
    PICKSCORE_PROCESSOR_PATH,
    _PreferenceMixEncoders,
    _score_preference_mix,
)

from .base import RewardScorer
from .registry import register_scorer


@register_scorer("preference_mix")
class PreferenceMixScorer(RewardScorer):
    """Score HPSv2.1, PickScore, and CLIPScore in one native deployment."""

    def __init__(
        self,
        hpsv2_pretrained_path: str,
        hpsv2_checkpoint_path: str,
        dtype: str | torch.dtype = "bfloat16",
        pickscore_model_path: str = PICKSCORE_MODEL_PATH,
        pickscore_processor_path: str = PICKSCORE_PROCESSOR_PATH,
        clipscore_model_path: str = CLIPSCORE_MODEL_PATH,
        max_batch_size: int = 16,
    ) -> None:
        if isinstance(max_batch_size, bool) or not isinstance(max_batch_size, int) or max_batch_size < 1:
            raise ValueError("PreferenceMix max_batch_size must be a positive integer")
        self.max_batch_size = max_batch_size
        self._encoder_config = {
            "hpsv2_pretrained_path": hpsv2_pretrained_path,
            "hpsv2_checkpoint_path": hpsv2_checkpoint_path,
            "dtype": dtype,
            "pickscore_model_path": pickscore_model_path,
            "pickscore_processor_path": pickscore_processor_path,
            "clipscore_model_path": clipscore_model_path,
        }
        self._encoders: _PreferenceMixEncoders | None = None

    def load(self, device: Any) -> None:
        self.device = torch.device(device)
        self._encoders = _PreferenceMixEncoders()
        self._encoders._load_encoders(device=self.device, **self._encoder_config)

    def score_batch(self, batch: list[dict[str, Any]]) -> list[dict[str, Any] | Exception]:
        if self._encoders is None:
            raise RuntimeError("PreferenceMixScorer has no weights; load(device) must run first")
        if not batch:
            return []
        device_name = get_device_name()
        device_context = (
            get_torch_device().device(self.device)
            if self.device.type == device_name and device_name != "cpu"
            else nullcontext()
        )
        scores = []
        with device_context:
            outputs = self._encoders._infer_requests([(request["prompt"], request["image"]) for request in batch])
            for request, output in zip(batch, outputs, strict=True):
                try:
                    score = _score_preference_mix(output, **request["score_kwargs"])
                except Exception as error:
                    scores.append(error)
                else:
                    scores.append(score)
        return scores

    def close(self) -> None:
        if self._encoders is not None:
            self._encoders._release_encoders()
            self._encoders = None


async def compute_score_preference_mix_batched(
    data_source: str,
    solution_image,
    ground_truth: str,
    extra_info: dict,
    reward_model,
    hpsv2_weight: float = 1.0,
    pickscore_weight: float = 1.0,
    clipscore_weight: float = 1.0,
    pickscore_divisor: float = 26.0,
    clipscore_scale: float = 2.5,
) -> dict[str, float]:
    """Submit one image to the native PreferenceMix scorer."""
    del data_source
    image = decoded_reward_image(solution_image, extra_info, scorer="Preference-mix reward")
    return await reward_model.score(
        {
            "prompt": ground_truth or "",
            "image": image,
            "score_kwargs": {
                "hpsv2_weight": hpsv2_weight,
                "pickscore_weight": pickscore_weight,
                "clipscore_weight": clipscore_weight,
                "pickscore_divisor": pickscore_divisor,
                "clipscore_scale": clipscore_scale,
            },
        }
    )
