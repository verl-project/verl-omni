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
"""CPU coverage for HPSv3 registration, frame batching, and weight lifecycle."""

import subprocess
import sys
from unittest.mock import MagicMock

import pytest
import torch

from verl_omni.utils.reward_score import hpsv3_reward
from verl_omni.utils.reward_score.scorers.hpsv3 import HPSv3Scorer


@pytest.mark.parametrize("limit", [1, 64])
def test_hpsv3_accepts_supported_request_limits(limit):
    assert HPSv3Scorer("checkpoint", max_batch_size=limit).max_batch_size == limit


@pytest.mark.parametrize("limit", [65, 128])
def test_hpsv3_rejects_requests_above_admission_capacity(limit):
    with pytest.raises(ValueError, match="max_batch_size must not exceed 64"):
        HPSv3Scorer("checkpoint", max_batch_size=limit)


def test_hpsv3_is_registered_in_fresh_process():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from verl_omni.utils.reward_score.scorers import get_scorer_cls; "
            "assert get_scorer_cls('hpsv3').__name__ == 'HPSv3Scorer'",
        ],
        check=True,
        timeout=180,
    )


def test_hpsv3_lifecycle_keeps_processor_device_in_sync(monkeypatch):
    inferencer = MagicMock()
    constructor = MagicMock(return_value=inferencer)
    monkeypatch.setattr(hpsv3_reward, "_HPSv3Inferencer", constructor)
    accelerator = torch.device("cuda:1")
    scorer = HPSv3Scorer("checkpoint")
    scorer.load(accelerator)
    constructor.assert_called_once_with(
        checkpoint_path="checkpoint", base_config=hpsv3_reward._BASE_MODEL, device=accelerator
    )

    scorer.sleep()
    inferencer.model.to.assert_called_once_with("cpu")
    assert inferencer.device == torch.device("cpu")
    scorer.wake_up()
    inferencer.model.to.assert_called_with(accelerator)
    assert inferencer.device == accelerator
    scorer.close()
    assert scorer.model is None and scorer._inferencer is None


def test_hpsv3_named_and_legacy_forward_the_same_ordered_frames(monkeypatch):
    batches = []

    def reward(images, prompts):
        pixels = [image.getpixel((0, 0))[0] for image in images]
        batches.append(list(zip(pixels, prompts, strict=True)))
        return torch.tensor([[float(pixel), 0.0] for pixel in pixels])

    inferencer = MagicMock()
    inferencer.reward.side_effect = reward
    monkeypatch.setattr(hpsv3_reward, "_HPSv3Inferencer", MagicMock(return_value=inferencer))
    monkeypatch.setattr(hpsv3_reward, "_get_inferencer", lambda *_: inferencer)

    def video(values):
        return torch.stack([torch.full((3, 2, 2), value, dtype=torch.uint8) for value in values])

    meta = {"media_kind": "video", "fps": 24, "frame_interval": 1}
    samples = [
        {"ground_truth": "first", "solution_image": video([1, 2, 3]), "extra_info": meta},
        {"ground_truth": "second", "solution_image": video([8, 9, 10]), "extra_info": meta},
    ]
    legacy_requests = [
        hpsv3_reward._ScoreRequest(
            prompt=sample["ground_truth"],
            solution_image=sample["solution_image"],
            extra_info=sample["extra_info"],
            checkpoint_path="checkpoint",
            device="cpu",
            max_batch_size=4,
            reward_scale=0.25,
            top_fraction=0.5,
            score_cap=9,
            future=MagicMock(),
        )
        for sample in samples
    ]
    legacy_scores = hpsv3_reward._score_batch(legacy_requests)
    legacy_batches = batches.copy()
    batches.clear()

    scorer = HPSv3Scorer("checkpoint")
    scorer.load("cpu")
    scoring_options = {"reward_scale": 0.25, "top_fraction": 0.5, "score_cap": 9}
    assert scorer.score_batch([sample | scoring_options for sample in samples]) == legacy_scores
    assert batches == legacy_batches
    assert batches == [
        [(1, "first"), (2, "first"), (3, "first"), (8, "second")],
        [(9, "second"), (10, "second")],
    ]
