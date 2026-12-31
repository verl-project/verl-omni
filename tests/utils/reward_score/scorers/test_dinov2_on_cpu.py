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

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from verl_omni.protocol.rollout_media import ArtifactContractError
from verl_omni.reward_loop.reward_model_executor import NativeRewardExecutor
from verl_omni.utils.reward_score.scorers.dinov2 import DINOv2Scorer, compute_score_dinov2_batched
from verl_omni.utils.reward_score.scorers.registry import get_scorer_cls
from verl_omni.workers.config.reward import RewardModelSpec


@pytest.fixture
def fake_checkpoint(monkeypatch):
    from transformers import AutoImageProcessor, Dinov2Model

    class Model(torch.nn.Module):
        config = SimpleNamespace(hidden_size=3)
        dtype = torch.float32

        def forward(self, pixel_values):
            assert not torch.is_grad_enabled() and not self.training
            assert len(pixel_values) <= 2
            return SimpleNamespace(last_hidden_state=torch.stack([pixel_values, -pixel_values], dim=1))

    def process(images, return_tensors, input_data_format=None):
        if isinstance(images, torch.Tensor):
            assert images.dtype == torch.uint8 and input_data_format == "channels_first"
            return SimpleNamespace(pixel_values=images[:, :, 0, 0])
        assert all(image.mode == "RGB" for image in images)
        return SimpleNamespace(pixel_values=torch.tensor([image.getpixel((0, 0)) for image in images]))

    monkeypatch.setattr(AutoImageProcessor, "from_pretrained", lambda path: process)
    monkeypatch.setattr(Dinov2Model, "from_pretrained", lambda path: Model())


@pytest.fixture
def scorer(fake_checkpoint):
    instance = get_scorer_cls("dinov2")(max_batch_size=2)
    instance.load("cpu")
    return instance


def test_encode_chunks_and_lifecycle(scorer):
    images = [Image.new("RGB", (4, 3), (3, 4, 0)), Image.new("L", (7, 5), 1), Image.new("RGB", (2, 2), "blue")]
    expected = torch.tensor([[0.6, 0.8, 0], [3**-0.5] * 3, [0, 0, 1]])
    assert scorer.encode_batch([]).shape == (0, 3)
    torch.testing.assert_close(scorer.encode_batch(images), expected)
    scorer.sleep()
    scorer.wake_up()
    torch.testing.assert_close(scorer.encode_batch(images[:1]), expected[:1])
    scorer.close()
    with pytest.raises(RuntimeError):
        scorer.encode_batch(images)


def test_rgb_batches_match_pil_across_chunks(scorer):
    colors = [(3, 4, 0), (0, 0, 255), (255, 127, 1)]
    expected = scorer.encode_batch([Image.new("RGB", (5, 4), color) for color in colors])
    nhwc = torch.zeros((3, 4, 5, 3), dtype=torch.uint8)
    nhwc[:, 0, 0] = torch.tensor(colors)
    nchw = nhwc.permute(0, 3, 1, 2)
    for batch in (nhwc, nchw, nchw.float() / 255, nhwc.half() / 255, nhwc.numpy(), nchw.numpy()):
        torch.testing.assert_close(scorer.encode_batch(batch), expected)
        assert scorer.encode_batch(batch[:0]).shape == (0, 3)
    torch.testing.assert_close(scorer.encode_batch(nhwc.numpy()[::-1]), expected.flip(0))


def test_float_pixels_round_to_nearest_uint8(scorer):
    pixels = torch.tensor([0.5, 1.0, 0.0]).view(1, 3, 1, 1)
    expected = scorer.encode_batch([Image.new("RGB", (1, 1), (128, 255, 0))])
    torch.testing.assert_close(scorer.encode_batch(pixels), expected)
    for invalid in (-0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            scorer.encode_batch(pixels.fill_(invalid))


def test_invalid_rgb_batches(scorer):
    for shape in ((3, 4, 5), (2, 4, 5, 4), (2, 3, 5, 3), (2, 3, 0, 4)):
        with pytest.raises(ValueError):
            scorer.encode_batch(torch.zeros(shape, dtype=torch.uint8))
    with pytest.raises(TypeError, match="uint8"):
        scorer.encode_batch(torch.zeros((2, 3, 4, 5), dtype=torch.int32))
    with pytest.raises(TypeError, match="uint8"):
        scorer.encode_batch(np.zeros((2, 4, 5, 3), dtype=np.float32))


def test_reference_pairs_preserve_error_slots(scorer):
    red = torch.zeros((3, 4, 4), dtype=torch.uint8)
    red[0] = 255
    other = red.roll(1, 0)
    info = {"media_kind": "image", "reference_image": red}
    batch = [
        {"solution_image": red, "extra_info": info},
        {"solution_image": red, "extra_info": {"media_kind": "image"}},
        {"solution_image": red.float(), "extra_info": info},
        {"solution_image": other, "extra_info": info},
        {"solution_image": other, "extra_info": dict(info, reference_image=other)},
    ]
    same, missing, invalid, different, second = scorer.score_batch(batch)
    assert same == {"score": 1.0}
    assert isinstance(missing, ValueError)
    assert isinstance(invalid, ArtifactContractError)
    assert different == {"score": 0.0}
    assert second == {"score": 1.0}
    assert scorer.score_batch([]) == []


def test_invalid_chunk_size():
    with pytest.raises(ValueError, match="max_batch_size"):
        DINOv2Scorer(max_batch_size=0)


@pytest.mark.asyncio
async def test_native_executor_scores_explicit_reference(fake_checkpoint):
    spec = RewardModelSpec(
        name="identity",
        backend="native",
        device_type="cpu",
        executor_config={
            "model": "pkg://verl_omni.utils.reward_score.scorers.dinov2:DINOv2Scorer",
            "kwargs": {"max_batch_size": 2},
        },
    )
    executor = NativeRewardExecutor(spec)
    reference = torch.zeros((3, 4, 4), dtype=torch.uint8)
    reference[0] = 1
    candidate = reference.clone()
    candidate[0], candidate[1] = 3, 4
    try:
        await executor.wake_up()
        result = await compute_score_dinov2_batched(
            data_source="edit",
            solution_image=candidate,
            ground_truth="change the background",
            extra_info={"media_kind": "image", "reference_image": reference},
            reward_model=executor,
        )
        assert result["score"] == pytest.approx(0.6)
    finally:
        await executor.close()
