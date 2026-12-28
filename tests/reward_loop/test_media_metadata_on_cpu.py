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
"""Generated media must reach scorers through both reward execution paths."""

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta
from verl import DataProto

from verl_omni.reward_loop.reward_manager import multi
from verl_omni.reward_loop.reward_manager.visual import VisualRewardManager
from verl_omni.trainer.diffusion.v1 import tq_utils


def _manager(monkeypatch, manager_cls, scorer, *, required=True):
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {"rollout": {"pipeline": {"output_type": "pt"}}},
            "reward": {
                "reward_functions": {"audio": {"path": "test", "name": "score", "required": required}},
                "reward_model": {"rollout": {}},
            },
        }
    )
    monkeypatch.setattr(multi, "load_extern_object", lambda *args: scorer)
    return manager_cls(config, tokenizer=None, compute_score=scorer)


def _data(monkeypatch, transport):
    audio = torch.arange(16, dtype=torch.float16).reshape(1, 1, 16)
    tensors = {"responses": torch.zeros(1, 4, 3, 8, 8, dtype=torch.uint8)}
    non_tensors = {
        "data_source": ["test"],
        "reward_model": [{"ground_truth": "prompt"}],
        "extra_info": [{"dataset_field": "kept", "audio": "reference audio"}],
    }
    metadata = {"media_kind": "video", "audio_sample_rate": 32000}
    if transport == "tool":
        non_tensors["tool_extra_fields"] = [{"audio": audio[0], **metadata}]
    elif transport in ("top", "both"):
        tensors["audio"] = audio
        non_tensors.update({key: [value] for key, value in metadata.items()})
        if transport == "both":
            non_tensors["tool_extra_fields"] = [{"audio": audio[0].clone(), **metadata}]
    else:
        payload = {**tensors, **non_tensors, "audio": audio, "extra_fields": [metadata]}
        monkeypatch.setattr(tq_utils.tq, "kv_batch_get", lambda **kwargs: payload)
        meta = KVBatchMeta(keys=["sample"], tags=[{}], partition_id="train")
        return tq_utils.diffusion_tq_batch_to_dataproto(meta), audio
    return DataProto.from_dict(tensors=tensors, non_tensors=non_tensors), audio


@pytest.mark.asyncio
@pytest.mark.parametrize("manager_cls", [VisualRewardManager, multi.MultiVisualRewardManager])
@pytest.mark.parametrize("transport", ["tool", "top", "tq", "both"])
async def test_generated_media_reaches_scorer(monkeypatch, manager_cls, transport):
    data, audio = _data(monkeypatch, transport)

    async def scorer(data_source, solution_image, ground_truth, extra_info):
        assert data_source == "test" and ground_truth == "prompt"
        assert solution_image.dtype == torch.uint8
        torch.testing.assert_close(extra_info["audio"], audio[0])
        assert extra_info["audio_sample_rate"] == 32000
        assert extra_info["media_kind"] == "video"
        assert extra_info["dataset_field"] == "kept"
        assert "responses" not in extra_info
        return {"score": 1.0}

    result = await _manager(monkeypatch, manager_cls, scorer).run_single(data)
    assert result["reward_score"] == 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize("manager_cls", [VisualRewardManager, multi.MultiVisualRewardManager])
@pytest.mark.parametrize("preview_name", ["video_preview", None])
async def test_latent_primary_and_decoded_artifacts_reach_real_reward_managers(monkeypatch, manager_cls, preview_name):
    """Reward reconstruction preserves latent responses and explicit preview selection."""
    from verl_omni.pipelines.rollout_media import MediaArtifact, MediaSpec, artifact_fields
    from verl_omni.utils.reward_score.clap import _get_audio

    latent = torch.zeros(16, 2, 2, 2, dtype=torch.float16)
    artifacts = {
        "video_latent": MediaArtifact(MediaSpec("video", "latent", "CTHW"), latent),
        "video_preview": MediaArtifact(
            MediaSpec("video", "decoded", "TCHW", fps=24), torch.zeros(3, 3, 2, 2, dtype=torch.uint8)
        ),
        "audio": MediaArtifact(MediaSpec("audio", "decoded", "CT", sample_rate=32000), torch.ones(2, 16)),
    }
    fields = artifact_fields(artifacts, "video_latent", preview_name)
    data = DataProto.from_dict(
        tensors={
            "responses": latent.unsqueeze(0),
            **{key: value.unsqueeze(0) for key, value in fields.items() if isinstance(value, torch.Tensor)},
        },
        non_tensors={
            "data_source": ["test"],
            "reward_model": [{"ground_truth": "prompt"}],
            **{key: [value] for key, value in fields.items() if not isinstance(value, torch.Tensor)},
        },
    )

    async def scorer(solution_image, extra_info, **kwargs):
        assert solution_image.dtype == torch.float16
        assert extra_info["media_artifacts"]["video_preview"].data.dtype == torch.uint8
        assert "preview_artifact" in extra_info and extra_info["preview_artifact"] == preview_name
        audio, rate = _get_audio(extra_info)
        assert rate == 32000 and audio.shape == (16,)
        return {"score": 1.0}

    manager = _manager(monkeypatch, manager_cls, scorer)
    manager.config.actor_rollout_ref.rollout.pipeline.output_type = "latent"
    result = await manager.run_single(data)
    assert result["reward_score"] == 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize("manager_cls", [VisualRewardManager, multi.MultiVisualRewardManager])
@pytest.mark.parametrize("mismatch", [False, True])
async def test_decoded_audio_primary_is_self_describing_not_inferred_from_pixel_config(
    monkeypatch, manager_cls, mismatch
):
    from verl_omni.pipelines.rollout_media import ArtifactContractError, MediaArtifact, MediaSpec, artifact_fields
    from verl_omni.utils.reward_score.clap import _get_audio

    audio = torch.ones(2, 16)
    fields = artifact_fields(
        {"audio": MediaArtifact(MediaSpec("audio", "decoded", "CT", sample_rate=32000), audio)}, "audio"
    )
    data = DataProto.from_dict(
        tensors={
            "responses": (audio + 1 if mismatch else audio).unsqueeze(0),
            **{key: value.unsqueeze(0) for key, value in fields.items() if isinstance(value, torch.Tensor)},
        },
        non_tensors={
            "data_source": ["test"],
            "reward_model": [{"ground_truth": "sound"}],
            **{key: [value] for key, value in fields.items() if not isinstance(value, torch.Tensor)},
        },
    )

    async def scorer(solution_image, extra_info, **kwargs):
        assert solution_image.dtype == torch.float32
        waveform, rate = _get_audio(extra_info)
        assert waveform.shape == (16,) and rate == 32000
        return {"score": 1.0}

    manager = _manager(monkeypatch, manager_cls, scorer)
    if mismatch:
        with pytest.raises(ArtifactContractError, match="responses projection"):
            await manager.run_single(data)
    else:
        result = await manager.run_single(data)
        assert result["reward_score"] == 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize("manager_cls", [VisualRewardManager, multi.MultiVisualRewardManager])
@pytest.mark.parametrize(
    "field, value",
    [
        ("media_kind", "image"),
        ("audio_sample_rate", 24000),
        ("preview_artifact", None),
        ("audio", torch.zeros(1, 16)),
    ],
)
async def test_conflicting_generated_media_sources_fail_before_scoring(monkeypatch, manager_cls, field, value):
    """Contradictory preview selectors fail before invoking a scorer."""
    from verl_omni.pipelines.rollout_media import ArtifactContractError

    data, _ = _data(monkeypatch, "top")
    if field == "preview_artifact":
        data.non_tensor_batch[field] = np.array(["video_preview"], dtype=object)
    data.non_tensor_batch["tool_extra_fields"] = np.array([{field: value}], dtype=object)

    async def scorer(**kwargs):
        pytest.fail("Conflicting generated media must not reach the scorer")

    with pytest.raises(ArtifactContractError, match=f"Conflicting rollout media field.*{field}"):
        await _manager(monkeypatch, manager_cls, scorer).run_single(data)


@pytest.mark.asyncio
async def test_gpu_smoke_image_fixture_declares_media_kind(monkeypatch):
    """The visual-reward GPU smoke fixture is raw uint8 pixels plus an explicit kind."""
    from verl_omni.pipelines.rollout_media import ArtifactContractError
    from verl_omni.utils.reward_score.jpeg_compressibility import compute_score
    from verl_omni.utils.reward_score.reward_utils import visual_reward_frames

    image = torch.randint(0, 256, (3, 8, 8), dtype=torch.uint8)
    data = DataProto.from_dict(
        tensors={"responses": image.unsqueeze(0)},
        non_tensors={
            "data_source": ["ocr"],
            "reward_model": [{"ground_truth": "OCR"}],
            "media_kind": ["image"],
            "extra_info": [{}],
        },
    )

    async def scorer(data_source, solution_image, ground_truth, extra_info, **kwargs):
        frames = visual_reward_frames(solution_image, extra_info)
        torch.testing.assert_close(frames, image.unsqueeze(0))
        assert compute_score(solution_image, extra_info) <= 0
        return {"score": 0.5, "genrm_response": "OCR"}

    result = await _manager(monkeypatch, VisualRewardManager, scorer).run_single(data)
    assert result["reward_score"] == 0.5

    undeclared = DataProto.from_dict(
        tensors={"responses": image.unsqueeze(0)},
        non_tensors={
            "data_source": ["ocr"],
            "reward_model": [{"ground_truth": "OCR"}],
            "extra_info": [{}],
        },
    )

    async def reject(**kwargs):
        visual_reward_frames(kwargs["solution_image"], kwargs["extra_info"])

    with pytest.raises(ArtifactContractError, match="media_kind"):
        await _manager(monkeypatch, VisualRewardManager, reject).run_single(undeclared)


@pytest.mark.asyncio
@pytest.mark.parametrize("manager_cls", [VisualRewardManager, multi.MultiVisualRewardManager])
@pytest.mark.parametrize(
    "projection",
    [
        "matching_nan",
        "matching_infinities",
        "matching_uint8",
        "value",
        "nan_placement",
        "infinity_sign",
        "shape",
        "dtype",
    ],
)
async def test_primary_projection_is_exact_with_matching_nans(monkeypatch, manager_cls, projection):
    from verl_omni.pipelines.rollout_media import ArtifactContractError, MediaArtifact, MediaSpec, artifact_fields

    primary = torch.tensor([float("nan"), float("inf"), -float("inf"), 1.0, 2.0, 3.0]).reshape(1, 2, 3)
    if projection == "matching_infinities":
        primary[0, 0, 0] = 0
    if projection == "matching_uint8":
        primary = torch.arange(6, dtype=torch.uint8).reshape(1, 2, 3)
    response = primary.clone()
    if projection == "value":
        response[0, 1, 0] = torch.nextafter(response[0, 1, 0], torch.tensor(float("inf")))
    elif projection == "nan_placement":
        response[0, 0, 0] = 1.0
        response[0, 1, 0] = float("nan")
    elif projection == "infinity_sign":
        response[0, 0, 1] = -float("inf")
    elif projection == "shape":
        response = response.reshape(1, 3, 2)
    elif projection == "dtype":
        response = response.double()
    representation = "decoded" if primary.dtype == torch.uint8 else "latent"
    fields = artifact_fields(
        {"primary": MediaArtifact(MediaSpec("image", representation, "CHW"), primary, context="projection regression")},
        "primary",
    )
    data = DataProto.from_dict(
        tensors={
            "responses": response.unsqueeze(0),
            **{key: value.unsqueeze(0) for key, value in fields.items() if isinstance(value, torch.Tensor)},
        },
        non_tensors={
            "data_source": ["test"],
            "reward_model": [{"ground_truth": "prompt"}],
            **{key: [value] for key, value in fields.items() if not isinstance(value, torch.Tensor)},
        },
    )
    calls = []

    async def scorer(solution_image, **kwargs):
        calls.append(solution_image)
        return {"score": 1.0}

    manager = _manager(monkeypatch, manager_cls, scorer, required=False)
    if projection.startswith("matching"):
        result = await manager.run_single(data)
        assert result["reward_score"] == 1.0
        assert len(calls) == 1
    else:
        with pytest.raises(ArtifactContractError, match="projection regression.*artifact=.*responses projection"):
            await manager.run_single(data)
        assert calls == []
