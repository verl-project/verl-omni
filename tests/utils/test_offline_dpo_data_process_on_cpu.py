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

import argparse
import asyncio
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from verl_omni.utils.reward_score.reward_utils import visual_reward_frames


def _load_module():
    path = Path(__file__).parents[2] / "examples/dpo_trainer/data_process/prepare_offline_dpo.py"
    spec = importlib.util.spec_from_file_location("prepare_offline_dpo", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


prepare_offline_dpo = _load_module()

ARGS = argparse.Namespace(data_source="ocr", reward_router_address="127.0.0.1:8000", reward_model_name="judge")


def _pixels(mode: str) -> Image.Image:
    rgb = np.array([[[0, 1, 2], [3, 4, 5], [250, 251, 252]], [[6, 7, 8], [9, 10, 11], [253, 254, 255]]], dtype=np.uint8)
    if mode == "RGBA":
        return Image.fromarray(np.concatenate([rgb, np.full((2, 3, 1), 7, dtype=np.uint8)], axis=-1), mode="RGBA")
    return Image.fromarray(rgb, mode="RGB")


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_score_image_passes_declared_uint8_chw_frames(mode):
    image = _pixels(mode)
    calls = []

    def reward_fn(**kwargs):
        calls.append(kwargs)
        frames = visual_reward_frames(kwargs["solution_image"], kwargs["extra_info"])
        return {"score": float(frames.float().mean())}

    score = asyncio.run(prepare_offline_dpo._score_image(reward_fn, image, "a sign", ARGS))

    (call,) = calls
    solution_image = call["solution_image"]
    assert solution_image.dtype == torch.uint8
    assert solution_image.shape == (3, 2, 3)
    assert solution_image.is_contiguous()
    assert torch.equal(solution_image, torch.from_numpy(np.asarray(image.convert("RGB"))).permute(2, 0, 1))
    assert call["extra_info"] == {"raw_prompt": "a sign", "prompt": "a sign", "media_kind": "image"}
    assert call["ground_truth"] == "a sign"
    assert call["data_source"] == "ocr"
    assert call["reward_router_address"] == "127.0.0.1:8000"
    assert call["model_name"] == "judge"
    assert score == pytest.approx(float(np.asarray(image.convert("RGB"), dtype=np.float32).mean()))


def test_score_image_awaits_async_reward_and_reads_score():
    async def reward_fn(**kwargs):
        return {"score": 0.25, "extra": 1.0}

    assert asyncio.run(prepare_offline_dpo._score_image(reward_fn, _pixels("RGB"), "p", ARGS)) == 0.25


def test_score_image_without_reward_fn_scores_zero():
    assert asyncio.run(prepare_offline_dpo._score_image(None, _pixels("RGB"), "p", ARGS)) == 0.0
