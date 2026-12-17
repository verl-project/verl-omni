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

"""BooGu preference math and independent named deployments."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from verl import DataProto

from verl_omni.pipelines.rollout_media import ArtifactContractError
from verl_omni.reward_loop import reward_model_executor as executor_module
from verl_omni.reward_loop.reward_manager.multi import MultiVisualRewardManager
from verl_omni.reward_loop.reward_model import NativeManagedRewardModel
from verl_omni.reward_loop.reward_model_executor import build_native_reward_executors
from verl_omni.utils.reward_score import clipscore_reward, hpsv2_reward, pickscore_reward, preference_mix_reward
from verl_omni.utils.reward_score.scorers import CLIPScoreScorer, HPSv2Scorer, PickScoreScorer, get_scorer_cls
from verl_omni.workers.config.reward import validate_reward_model_terms


class _Encoder:
    def __init__(self, device, dtype=None):
        self.device = torch.device(device)
        self.dtype = dtype
        self.model = torch.nn.Linear(1, 1)

    def _encode(self, prompts, images):
        return {
            "text_embeddings": torch.tensor([[2.0 if prompt == "cat" else -2.0, 0.0] for prompt in prompts]),
            "image_embeddings": torch.tensor([[3.0, image.getpixel((0, 0))[0]] for image in images]),
            "logit_scale": torch.tensor(26.0),
        }


class _HPS(_Encoder):
    def __init__(self, pretrained_path, checkpoint_path, device):
        super().__init__(device)

    def infer(self, images, prompts):
        return self._encode(prompts, images)


class _CLIP(_Encoder):
    def __init__(self, device, dtype, model_path):
        super().__init__(device, dtype)

    def infer(self, prompts, images):
        return self._encode(prompts, images)


class _Pick(_CLIP):
    def __init__(self, *, device, dtype, model_path, processor_path):
        super().__init__(device, dtype, model_path)


@pytest.fixture
def fake_encoders(monkeypatch):
    monkeypatch.setattr(hpsv2_reward, "_HPSv2Scorer", _HPS)
    monkeypatch.setattr(clipscore_reward, "CLIPScoreInferencer", _CLIP)
    monkeypatch.setattr(pickscore_reward, "_PickScoreInferencer", _Pick)
    monkeypatch.setattr(preference_mix_reward, "_HPSv2Scorer", _HPS)
    monkeypatch.setattr(preference_mix_reward, "_PickScoreInferencer", _Pick)
    monkeypatch.setattr(preference_mix_reward, "CLIPScoreInferencer", _CLIP)
    monkeypatch.setattr(executor_module, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(executor_module, "get_device_id", lambda: 0)


def _image(pixel):
    return torch.full((3, 2, 2), pixel, dtype=torch.uint8)


def _request(prompt, pixel):
    return {"solution_image": _image(pixel), "ground_truth": prompt, "extra_info": {"media_kind": "image"}}


@pytest.mark.parametrize(
    ("name", "scorer_cls", "kwargs"),
    [
        ("hpsv2", HPSv2Scorer, {"model_path": "hps-checkpoint", "pretrained_path": "hps-base"}),
        ("clipscore", CLIPScoreScorer, {"dtype": "float32"}),
    ],
)
def test_registered_scorer_keeps_sample_order_and_owns_one_model(fake_encoders, name, scorer_cls, kwargs):
    scorer = scorer_cls(**kwargs, max_batch_size=2)
    assert get_scorer_cls(name) is scorer_cls
    assert scorer.max_batch_size == 2
    assert scorer.model is None
    scorer.load("cpu")
    model = scorer.model
    assert isinstance(model, torch.nn.Module)
    first = _request("cat", 0)
    bad = {**first, "solution_image": _image(0).float()}
    last = _request("dog", 3)
    if name == "clipscore":
        first["scale_factor"] = 0.7
    scores = scorer.score_batch([first, bad, {**first, "ground_truth": ["bad"]}, last])
    assert scores[0]["score"] == pytest.approx(0.7 if name == "clipscore" else 1.0)
    assert isinstance(scores[1], ArtifactContractError)
    assert isinstance(scores[2], TypeError)
    assert scores[3]["score"] == pytest.approx(0.0 if name == "clipscore" else -(2**-0.5))
    scorer.sleep()
    scorer.wake_up()
    assert scorer.model is model
    scorer.close()
    assert scorer.model is None and scorer._inferencer is None


@pytest.mark.asyncio
async def test_documented_deployments_match_legacy_preference_formulas(fake_encoders):
    repo = Path(__file__).resolve().parents[4]
    readme = (repo / "examples/diffusionnft_trainer/boogu_image/README.md").read_text()
    example = readme.split("### Preference reward", 1)[1].split("```yaml\n", 1)[1].split("```", 1)[0]
    with initialize_config_dir(config_dir=str(repo / "verl_omni/trainer/config"), version_base=None):
        base = compose(config_name="diffusion_trainer")
    config = OmegaConf.merge(OmegaConf.to_container(base), OmegaConf.create(example))
    config.reward.reward_functions.hpsv2.weight = 2.0
    config.reward.reward_functions.pickscore.weight = 0.5
    config.reward.reward_functions.clipscore.weight = 3.0
    config.reward.reward_functions.clipscore.scale_factor = 1.3
    validate_reward_model_terms(config)
    models = config.reward.models
    assert [list(model.placement.devices) for model in models.values()] == [[0], [1], [2]]
    specs = {name: NativeManagedRewardModel(name, model).executor_spec for name, model in models.items()}
    executors = build_native_reward_executors(specs)
    manager = MultiVisualRewardManager(config, MagicMock(), compute_score=None)
    manager.set_reward_executors(None, executors)

    legacy = preference_mix_reward.PreferenceMixNativeModel("hps-base", "hps-checkpoint", dtype="float32")
    try:
        for executor in executors.values():
            await executor.wake_up()
        assert type(executors["pickscore"]._model) is PickScoreScorer
        assert executors["pickscore"]._model.dtype is torch.float32
        expected = await preference_mix_reward.compute_score_preference_mix(
            data_source="pickapic_v1",
            reward_model=legacy,
            **_request("cat", 3),
            hpsv2_weight=2.0,
            pickscore_weight=0.5,
            clipscore_weight=3.0,
            clipscore_scale=1.3,
        )
        data = DataProto.from_dict(
            tensors={"responses": _image(3).unsqueeze(0)},
            non_tensors={
                "data_source": ["pickapic_v1"],
                "reward_model": [{"ground_truth": "cat"}],
                "media_kind": ["image"],
                "extra_info": [{}],
            },
        )
        result = await manager.run_single(data)
        assert result["reward_score"] == pytest.approx(expected["score"])
        metrics = result["reward_extra_info"]
        for name in ("hpsv2", "pickscore", "clipscore"):
            assert metrics[f"reward/{name}/{name}_raw"] == pytest.approx(expected[f"{name}_raw"])
    finally:
        for executor in executors.values():
            await executor.close()
        await legacy.close()
