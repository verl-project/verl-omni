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
"""Run HPSv3 preference scoring in the native reward executor."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import torch
from verl.utils.distributed.device import get_device_name, get_torch_device

from verl_omni.utils.reward_score.scorers.base import RewardScorer
from verl_omni.utils.reward_score.scorers.registry import register_scorer

if TYPE_CHECKING:
    from PIL import Image
    from verl import DataProto

    from verl_omni.reward_loop.reward_model_executor import NativeRewardExecutor
    from verl_omni.utils.reward_score import hpsv3_reward

__all__ = ["HPSv3Scorer", "compute_score_hpsv3_batched"]

_MAX_REQUEST_LIMIT = 64
_DEFAULT_FRAME_LIMIT = 4


@register_scorer("hpsv3")
class HPSv3Scorer(RewardScorer):
    """Batch requests while limiting the number of frames in each model forward."""

    max_batch_size = _MAX_REQUEST_LIMIT
    supports_cpu_offload = True

    def __init__(
        self,
        model_path: str,
        base_model_path: str | None = None,
        max_batch_size: int = _MAX_REQUEST_LIMIT,
        max_frames_per_forward: int = _DEFAULT_FRAME_LIMIT,
    ) -> None:
        self.max_batch_size = self._positive_int("max_batch_size", max_batch_size)
        if self.max_batch_size > _MAX_REQUEST_LIMIT:
            raise ValueError(f"max_batch_size must not exceed {_MAX_REQUEST_LIMIT}, got {self.max_batch_size}")
        self.max_frames_per_forward = self._positive_int("max_frames_per_forward", max_frames_per_forward)
        self.model_path = model_path
        self.base_model_path = base_model_path
        self._inferencer: hpsv3_reward._HPSv3Inferencer | None = None

    def load(self, device: Any) -> None:
        """Build one legacy inferencer owned by this deployment."""
        from verl_omni.utils.reward_score import hpsv3_reward

        target = torch.device(device)
        self._inferencer = hpsv3_reward._HPSv3Inferencer(
            checkpoint_path=self.model_path,
            base_config=self.base_model_path if self.base_model_path is not None else hpsv3_reward._BASE_MODEL,
            device=target,
        )
        self.model = self._inferencer.model
        self.device = target

    def score_batch(self, batch: list[dict[str, Any]]) -> list[dict[str, Any] | Exception]:
        """Group frames in request order and return a result for each request."""
        from verl_omni.utils.reward_score import hpsv3_reward

        frames: list[tuple[int, str, Image.Image]] = []
        errors: list[Exception | None] = [None] * len(batch)
        raw_scores: list[list[float]] = [[] for _ in batch]
        for index, request in enumerate(batch):
            try:
                prompt, images = self._prepare_frames(request)
                frames.extend((index, prompt, image) for image in images)
            except Exception as error:
                errors[index] = error

        if frames:
            self._score_frames(frames, raw_scores, errors)

        results: list[dict[str, Any] | Exception] = []
        for request, scores, error in zip(batch, raw_scores, errors, strict=True):
            if error is not None:
                results.append(error)
                continue
            if not scores:
                results.append(RuntimeError("HPSv3 reward produced no frame scores"))
                continue
            raw_score = hpsv3_reward._aggregate_frame_scores(
                scores, request.get("top_fraction", 1.0), request.get("score_cap")
            )
            results.append({"score": raw_score * request.get("reward_scale", 0.1), "hpsv3_raw": raw_score})
        return results

    def _score_frames(
        self, frames: list[tuple[int, str, Image.Image]], raw_scores: list[list[float]], errors: list[Exception | None]
    ) -> None:
        inferencer = self._require_inferencer()
        device_name = get_device_name()
        context = (
            get_torch_device().device(self.device)
            if self.device.type == device_name and device_name != "cpu"
            else nullcontext()
        )
        with context:
            for start in range(0, len(frames), self.max_frames_per_forward):
                chunk = frames[start : start + self.max_frames_per_forward]
                try:
                    indices, prompts, images = zip(*chunk, strict=True)
                    scores = inferencer.reward(list(images), list(prompts))[:, 0].detach().cpu().tolist()
                    for index, score in zip(indices, scores, strict=True):
                        raw_scores[index].append(score)
                except Exception as error:
                    for index, _, _ in chunk:
                        errors[index] = error

    @staticmethod
    def _prepare_frames(request: dict[str, Any]) -> tuple[str, list[Image.Image]]:
        from verl_omni.utils.reward_score import hpsv3_reward

        num_frames = request.get("num_frames")
        if num_frames is not None and num_frames <= 0:
            raise ValueError("num_frames must be positive.")
        if not 0 < request.get("top_fraction", 1.0) <= 1:
            raise ValueError("top_fraction must be in (0, 1].")
        prompt = request.get("ground_truth") or ""
        prompt_key = request.get("prompt_key")
        if prompt_key is not None:
            batch = request.get("batch")
            if batch is None or len(batch) != 1:
                raise ValueError("HPSv3 prompt_key requires a single-sample batch.")
            prompt = batch[0].non_tensor_batch["reward_inputs"]["text"][prompt_key]
        images = hpsv3_reward._select_reward_frames(
            request.get("solution_image"), request.get("extra_info"), num_frames
        )
        if not images:
            raise ValueError("HPSv3 reward requires at least one image frame")
        return prompt, images

    def wake_up(self) -> None:
        """Restore the model and the processor's input device."""
        super().wake_up()
        self._require_inferencer().device = self.device

    def sleep(self) -> None:
        """Park weights and set the processor's input device to CPU."""
        super().sleep()
        self._require_inferencer().device = torch.device("cpu")

    def close(self) -> None:
        """Release both references to the loaded model."""
        super().close()
        self._inferencer = None

    def _require_inferencer(self) -> hpsv3_reward._HPSv3Inferencer:
        if self._inferencer is None:
            raise RuntimeError("HPSv3Scorer has no weights; load(device) must run first")
        return self._inferencer

    @staticmethod
    def _positive_int(name: str, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
        return value


async def compute_score_hpsv3_batched(
    data_source: str,
    solution_image: torch.Tensor | None,
    ground_truth: str,
    extra_info: dict[str, Any],
    reward_model: NativeRewardExecutor,
    reward_scale: float = 0.1,
    *,
    batch: DataProto | None = None,
    prompt_key: str | None = None,
    num_frames: int | None = None,
    top_fraction: float = 1.0,
    score_cap: float | None = None,
) -> dict[str, Any]:
    """Send one sample to the native executor that owns the HPSv3 model."""
    return await reward_model.score(
        {
            "data_source": data_source,
            "solution_image": solution_image,
            "ground_truth": ground_truth,
            "extra_info": extra_info,
            "reward_scale": reward_scale,
            "batch": batch,
            "prompt_key": prompt_key,
            "num_frames": num_frames,
            "top_fraction": top_fraction,
            "score_cap": score_cap,
        }
    )
