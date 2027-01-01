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
"""Native audio/video scorer contracts with CPU tensors and injected models."""

import importlib
import math
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
import torch

from verl_omni.protocol.rollout_media import ArtifactContractError, MediaArtifact, MediaSpec, artifact_fields

# Load only scorers, avoiding top-level engine/rollout auto-registration on CPU.
_PACKAGE = "native_av_scorers_under_test"
package = ModuleType(_PACKAGE)
package.__path__ = [str(Path(__file__).parents[3] / "verl_omni/utils/reward_score")]
sys.modules[_PACKAGE] = package
audiobox, clap, desync, hpsv3_reward, videoalign, reward_utils = (
    importlib.import_module(f"{_PACKAGE}.{name}")
    for name in ("audiobox", "clap", "desync", "hpsv3_reward", "videoalign", "reward_utils")
)


def _batch(*, audio=None, sample_rate=48000, video=None, fps=24.0):
    tensors = {}
    if audio is not None:
        tensors["audio"] = audio
    if video is not None:
        tensors["responses"] = video
    return [
        SimpleNamespace(
            batch=tensors,
            non_tensor_batch={
                "audio_sample_rate": sample_rate,
                "audio_layout": "CT",
                "fps": fps,
                "reward_inputs": {"text": {"audio": "audio prompt", "video": "video prompt"}},
            },
        )
    ]


def _video(values):
    return torch.stack([torch.full((3, 2, 2), value, dtype=torch.uint8) for value in values])


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_named_audio_rejects_nonfinite_samples(value):
    with pytest.raises(ArtifactContractError, match="finite"):
        reward_utils.get_audio(
            {
                "media_artifacts": {
                    "audio": MediaArtifact(
                        MediaSpec("audio", "decoded", "CT", sample_rate=48000), torch.full((1, 16), value)
                    ),
                }
            }
        )


@pytest.mark.asyncio
async def test_clap_native_named_audio_is_authoritative():
    model = SimpleNamespace(
        infer=AsyncMock(
            return_value={
                "audio_embeddings": torch.tensor([[1.0, 0.0]]),
                "text_embeddings": torch.tensor([[1.0, 0.0]]),
            }
        )
    )
    info = {
        "media_artifacts": {
            "audio": MediaArtifact(MediaSpec("audio", "decoded", "CT", sample_rate=48000), torch.ones(2, 16)),
        },
    }
    result = await clap.compute_score(
        data_source="test",
        ground_truth="prompt",
        extra_info=info,
        reward_model=model,
        batch=_batch(audio=torch.zeros(2, 16)),
    )
    assert result == {"score": pytest.approx(1.0), "source_sample_rate": 48000}
    assert model.infer.await_args.args[0][0].tolist() == pytest.approx([1.0] * 16)
    info["media_artifacts"] = {}
    model.infer.reset_mock()
    with pytest.raises(ArtifactContractError, match="absent"):
        await clap.compute_score(
            "test", None, "prompt", info, reward_model=model, batch=_batch(audio=torch.zeros(2, 16))
        )
    model.infer.assert_not_awaited()


@pytest.mark.asyncio
async def test_hpsv3_native_missing_preview_does_not_score_latents():
    model = SimpleNamespace(infer=AsyncMock())
    with pytest.raises(ArtifactContractError, match="preview"):
        await hpsv3_reward.compute_score_hpsv3(
            "test",
            torch.zeros(4, 5, 2, 2),
            "prompt",
            {"media_artifacts": {}, "preview_artifact": "video"},
            reward_model=model,
            num_frames=3,
        )
    model.infer.assert_not_awaited()


def test_audio_batch_overrides_extra_info_for_all_scorers():
    info = reward_utils.audio_info_from_batch(
        {"audio": torch.zeros(4), "audio_sample_rate": 8000},
        _batch(audio=torch.ones(4), sample_rate=16000),
        scorer="Audio",
    )
    waveform, rate = reward_utils.get_audio(info)
    assert waveform.tolist() == [1.0] * 4
    assert rate == 16000
    with pytest.raises(ValueError, match="exactly one sample"):
        reward_utils.audio_info_from_batch({}, _batch() * 2, scorer="Audio")


def test_hpsv3_and_videoalign_reject_out_of_range_float_pixels():
    frame = torch.full((3, 2, 2), 1.1)
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        hpsv3_reward._frame_to_pil(frame)
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        videoalign._sample_video(frame.unsqueeze(0).expand(2, -1, -1, -1), 24.0)


def test_desync_head_mask_compat_is_instance_scoped(monkeypatch):
    class ASTBase(torch.nn.Module):
        pass

    class Synchformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.audio = ASTBase()

    monkeypatch.setitem(
        sys.modules,
        "flow_grpo.audio_video_align.synchformer.hf_src.modeling_ast",
        SimpleNamespace(ASTPreTrainedModel=ASTBase),
    )
    model = Synchformer()
    untouched = ASTBase()
    desync._install_ast_head_mask_compat(model)
    assert callable(model.audio.get_head_mask)
    assert not hasattr(ASTBase, "get_head_mask")
    assert not hasattr(untouched, "get_head_mask")


@pytest.mark.asyncio
async def test_clap_native_audio_prompt_and_calibration():
    model = SimpleNamespace(
        infer=AsyncMock(
            return_value={
                "audio_embeddings": torch.tensor([[3.0, 4.0]]),
                "text_embeddings": torch.tensor([[0.0, 2.0]]),
            }
        )
    )
    result = await clap.compute_score(
        "test",
        None,
        "fallback",
        {},
        reward_model=model,
        batch=_batch(audio=torch.ones(2, 480)),
        prompt_key="audio",
        score_scale=2.0,
        score_offset=-0.5,
        score_max=1.0,
    )
    assert result == {"score": pytest.approx(1.0), "source_sample_rate": 48000}
    waveforms, prompts = model.infer.call_args.args
    assert prompts == ["audio prompt"]
    assert waveforms[0].shape == (480,)
    assert waveforms[0].tolist() == pytest.approx([1.0] * 480)


@pytest.mark.asyncio
@pytest.mark.parametrize("max_batch_size, batch_sizes", [(1, [1, 1, 1]), (2, [2, 1]), (4, [3])])
async def test_hpsv3_frame_inference_preserves_order_and_batch_limit(max_batch_size, batch_sizes):
    async def infer(images, prompts):
        assert prompts == ["video prompt"] * len(images)
        return torch.tensor([[float(image.getpixel((0, 0))[0]), -1.0] for image in images])

    model = SimpleNamespace(infer=AsyncMock(side_effect=infer))
    images = [hpsv3_reward._frame_to_pil(frame) for frame in _video([5, 1, 3])]

    scores = await hpsv3_reward._infer_frame_scores(model, images, "video prompt", max_batch_size)

    assert scores == pytest.approx([5.0, 1.0, 3.0])
    assert [len(call.args[0]) for call in model.infer.await_args_list] == batch_sizes


@pytest.mark.asyncio
async def test_hpsv3_frame_inference_rejects_empty_input():
    model = SimpleNamespace(infer=AsyncMock())
    with pytest.raises(ValueError, match="at least one image frame"):
        await hpsv3_reward._infer_frame_scores(model, [], "video prompt", 2)
    model.infer.assert_not_awaited()


@pytest.mark.asyncio
async def test_hpsv3_native_frame_sampling_microbatches_and_top_scores():
    async def infer(images, prompts):
        assert prompts == ["video prompt"] * len(images)
        return torch.tensor([[float(image.getpixel((0, 0))[0]), -1.0] for image in images])

    model = SimpleNamespace(infer=AsyncMock(side_effect=infer))
    result = await hpsv3_reward.compute_score_hpsv3(
        "test",
        torch.zeros(4, 5, 2, 2),
        "fallback",
        {
            "media_artifacts": {
                "video": MediaArtifact(MediaSpec("video", "decoded", "TCHW", fps=24), _video([1, 2, 3, 4, 5])),
            },
            "preview_artifact": "video",
        },
        reward_model=model,
        batch=_batch(),
        prompt_key="video",
        num_frames=3,
        max_batch_size=2,
        top_fraction=0.5,
        score_cap=4.0,
    )
    assert model.infer.await_count == 2
    assert result == {"score": pytest.approx(0.35), "hpsv3_raw": pytest.approx(3.5)}


@pytest.mark.parametrize("fraction, cap, expected", [(1.0, None, 3.0), (0.5, None, 4.0), (0.5, 4.0, 3.5)])
def test_hpsv3_frame_aggregation(fraction, cap, expected):
    assert hpsv3_reward._aggregate_frame_scores([1.0, 3.0, 5.0], fraction, cap) == pytest.approx(expected)


def test_hpsv3_default_and_uniform_frame_selection():
    video = _video(range(9))
    info = {"media_kind": "video", "fps": 24}
    assert [im.getpixel((0, 0))[0] for im in hpsv3_reward._select_reward_frames(video, info, None)] == [0, 4, 8]
    assert [im.getpixel((0, 0))[0] for im in hpsv3_reward._select_reward_frames(video, info, 3)] == [0, 4, 8]


@pytest.mark.asyncio
@pytest.mark.parametrize("named", [False, True])
async def test_audiobox_native_duration_weighted_windows(named):
    async def infer(windows, masks):
        assert windows.shape == (2, 1, 160000)
        assert masks.sum(dim=(1, 2)).tolist() == [160000, 80000]
        return {
            "predictions": {axis: torch.tensor([1.0, 3.0]) for axis in audiobox._AXES},
            "target_transform": {axis: (1.0, 2.0) for axis in audiobox._AXES},
        }

    result = await audiobox.compute_score(
        reward_model=SimpleNamespace(infer=AsyncMock(side_effect=infer)),
        extra_info={
            "media_artifacts": {
                "audio": MediaArtifact(MediaSpec("audio", "decoded", "CT", sample_rate=16000), torch.ones(1, 240000)),
            },
        }
        if named
        else {},
        batch=_batch(audio=torch.ones(1, 240000), sample_rate=16000),
    )
    # De-normalized windows score 3 and 7; CE+CU-PC+PQ gives 2x each.
    assert result["score"] == pytest.approx(((3.0 * 2 + 7.0) / 3) * 2 * 0.025)


def test_audiobox_windows_preserve_tail_and_mask_padding():
    windows, masks, weights = audiobox._make_windows([torch.ones(160003), torch.ones(2) * 2])
    assert windows.shape == (3, 1, 160000)
    assert weights == pytest.approx([1.0, 3 / 160000, 2 / 160000])
    assert masks.sum(dim=(1, 2)).tolist() == [160000, 3, 2]
    torch.testing.assert_close(windows[1, 0, :3], torch.ones(3))
    assert torch.count_nonzero(windows[1, 0, 3:]) == 0


@pytest.mark.asyncio
async def test_audiobox_native_accepts_streamed_numeric_object_audio_and_numpy_rate():
    async def infer(windows, masks):
        assert windows.shape == (1, 1, 160000)
        assert masks.sum().item() == 1600
        return {
            "predictions": {axis: torch.tensor([1.0]) for axis in audiobox._AXES},
            "target_transform": {axis: (0.0, 1.0) for axis in audiobox._AXES},
        }

    model = SimpleNamespace(infer=AsyncMock(side_effect=infer))
    waveform = np.array([[1.0] * 1600], dtype=object)
    rate = np.array([16000])
    result = await audiobox.compute_score(reward_model=model, batch=_batch(audio=waveform, sample_rate=rate))

    assert result["score"] == pytest.approx(0.05)
    model.infer.assert_awaited_once()
    assert waveform.dtype == object and rate.tolist() == [16000]


@pytest.mark.asyncio
@pytest.mark.parametrize("named", [False, True])
async def test_videoalign_native_sampling_prompt_and_calibration(named):
    model = SimpleNamespace(infer=AsyncMock(return_value=torch.tensor([[3.0, 5.0, 7.0]])))
    result = await videoalign.compute_score(
        reward_model=model,
        solution_image=torch.zeros(4, 8, 2, 2) if named else None,
        extra_info={
            "media_artifacts": {
                "video": MediaArtifact(MediaSpec("video", "decoded", "TCHW", fps=48), _video(range(8))),
            },
            "preview_artifact": "video",
        }
        if named
        else {},
        batch=_batch(video=_video(range(8)), fps=48),
        fps=48,
        prompt_key="video",
        score_weights=[0.5, 0.0, 0.5],
        score_means=[1.0, 0.0, 3.0],
        score_stds=[2.0, 1.0, 2.0],
    )
    assert result["score"] == pytest.approx(1.5)
    videos, prompts = model.infer.call_args.args
    assert prompts == ["video prompt"]
    assert videos[0][:, 0, 0, 0].tolist() == [0, 2, 5, 7]
    assert videos[0].dtype == torch.uint8


@pytest.mark.parametrize("count, fps, expected", [(8, 48, [0, 2, 5, 7]), (2, 24, [0, 1])])
def test_videoalign_temporal_sampling(count, fps, expected):
    sampled, indices = videoalign._sample_video(_video(range(count)), fps)
    assert indices == expected
    assert sampled[:, 0, 0, 0].tolist() == expected


def test_desync_temporal_sampling_uses_frame_centers():
    sampled = desync._temporal_resample_video(_video(range(8)), 50.0)
    assert sampled[:, 0, 0, 0].tolist() == [0, 2, 4, 6]


@pytest.mark.asyncio
@pytest.mark.parametrize("named", [False, True])
async def test_desync_native_preparation_and_offset_score(named):
    async def infer(video, audio):
        assert video.shape == (1, 200, 3, 224, 224)
        assert audio.shape == (1, 128000)
        assert torch.all(video[:, 2:] == -1)
        assert torch.count_nonzero(audio[:, 1600:]) == 0
        logits = torch.zeros(2, 1, 21)
        logits[0, 0, 10] = 1  # zero offset
        logits[1, 0, 15] = 1  # one-second offset
        return logits

    result = await desync.compute_score(
        reward_model=SimpleNamespace(infer=AsyncMock(side_effect=infer)),
        solution_image=torch.zeros(4, 2, 2, 2) if named else None,
        extra_info={
            "media_artifacts": {
                "video": MediaArtifact(MediaSpec("video", "decoded", "TCHW", fps=25), _video([0, 255])),
                "audio": MediaArtifact(MediaSpec("audio", "decoded", "CT", sample_rate=16000), torch.ones(1, 1600)),
            },
            "preview_artifact": "video",
        }
        if named
        else {},
        batch=_batch(video=_video([0, 255]), audio=torch.ones(1, 1600), sample_rate=16000, fps=25),
        fps=25,
    )
    assert result["score"] == pytest.approx(2 / 3)


@pytest.mark.asyncio
async def test_desync_native_accepts_streamed_numeric_object_audio_and_numpy_rate():
    logits = torch.zeros(2, 1, 21)
    logits[:, 0, 10] = 1
    model = SimpleNamespace(infer=AsyncMock(return_value=logits))
    waveform = np.array([[1.0] * 1600], dtype=object)
    rate = np.array([16000])

    result = await desync.compute_score(
        reward_model=model,
        batch=_batch(video=_video([0, 255]), audio=waveform, sample_rate=rate, fps=25),
        fps=25,
    )

    assert result["score"] == pytest.approx(1.0)
    model.infer.assert_awaited_once()
    assert waveform.dtype == object and rate.tolist() == [16000]


@pytest.mark.asyncio
@pytest.mark.parametrize("scorer", [videoalign, desync])
@pytest.mark.parametrize("fps", [0, float("nan")])
async def test_av_scorers_reject_invalid_fps_before_inference(scorer, fps):
    model = SimpleNamespace(infer=AsyncMock())
    with pytest.raises(ValueError, match="fps must be finite and positive"):
        await scorer.compute_score(reward_model=model, solution_image=_video([0, 1]), fps=fps)
    model.infer.assert_not_awaited()


@pytest.mark.asyncio
async def test_videoalign_rejects_nonfinite_model_scores():
    model = SimpleNamespace(infer=AsyncMock(return_value=torch.tensor([[float("nan"), 0.0, 0.0]])))
    with pytest.raises(ValueError, match="score must be finite"):
        await videoalign.compute_score(
            reward_model=model, solution_image=_video([0, 1]), fps=24, ground_truth="video prompt"
        )


@pytest.mark.asyncio
async def test_audiobox_rejects_invalid_model_output():
    model = SimpleNamespace(infer=AsyncMock(return_value={"predictions": {}, "target_transform": {}}))
    with pytest.raises(ValueError, match="AudioBox CE output"):
        await audiobox.compute_score(reward_model=model, batch=_batch(audio=torch.ones(1, 8), sample_rate=16000))


@pytest.mark.asyncio
async def test_clap_native_resamples_to_model_rate_and_preserves_source_rate():
    model = SimpleNamespace(
        infer=AsyncMock(
            return_value={
                "audio_embeddings": torch.tensor([[1.0, 0.0]]),
                "text_embeddings": torch.tensor([[1.0, 0.0]]),
            }
        )
    )
    result = await clap.compute_score(
        "test",
        None,
        "prompt",
        {
            "audio": torch.ones(1, 160),
            "audio_sample_rate": 16000,
        },
        reward_model=model,
    )
    assert result == {"score": pytest.approx(1.0), "source_sample_rate": 16000}
    waveforms, prompts = model.infer.call_args.args
    assert waveforms[0].shape == (480,)
    assert prompts == ["prompt"]


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", [None, "", "  "])
async def test_videoalign_rejects_empty_text_before_inference(prompt):
    model = SimpleNamespace(infer=AsyncMock())
    with pytest.raises(ValueError, match="non-empty text prompt"):
        await videoalign.compute_score(reward_model=model, solution_image=_video([0, 1]), fps=24, ground_truth=prompt)
    model.infer.assert_not_awaited()


def test_desync_serializes_inference_on_cpu(monkeypatch):
    monkeypatch.setattr(desync, "_load_components", lambda *args: (torch.nn.Identity(), torch.nn.Identity()))
    model = desync.DeSyncModel("unused", "cpu", "unused")
    first_entered, second_attempted, second_entered, release = (threading.Event() for _ in range(4))

    def infer(video, audio):
        assert model._infer_lock.locked()
        if video == 1:
            first_entered.set()
            assert release.wait(5)
        else:
            second_entered.set()
        return video

    monkeypatch.setattr(model, "_infer_micro_batch", infer)

    def second_call():
        second_attempted.set()
        return model.infer(2, None)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(model.infer, 1, None)
        try:
            assert first_entered.wait(5)
            second = pool.submit(second_call)
            assert second_attempted.wait(5)
            assert not second_entered.wait(0.1)
        finally:
            release.set()
        assert first.result(timeout=5) == 1
        assert second.result(timeout=5) == 2
    assert second_entered.is_set()


@pytest.mark.parametrize("fail", [False, True])
def test_desync_npu_fastpath_changes_are_locked_and_restored(monkeypatch, fail):
    monkeypatch.setattr(desync, "_load_components", lambda *args: (torch.nn.Identity(), torch.nn.Identity()))
    model = desync.DeSyncModel("unused", "cpu", "unused")
    model.device = SimpleNamespace(type="npu")
    flags = [True]
    monkeypatch.setattr(torch.backends.mha, "get_fastpath_enabled", lambda: flags[-1])

    def set_flag(enabled):
        assert model._infer_lock.locked()
        assert desync._MHA_FASTPATH_LOCK.locked()
        flags.append(enabled)

    def infer(*args):
        assert flags[-1] is False
        if fail:
            raise RuntimeError("inference failed")
        return "logits"

    monkeypatch.setattr(torch.backends.mha, "set_fastpath_enabled", set_flag)
    monkeypatch.setattr(model, "_infer_micro_batch", infer)
    if fail:
        with pytest.raises(RuntimeError, match="inference failed"):
            model.infer(None, None)
    else:
        assert model.infer(None, None) == "logits"
    assert flags == [True, False, True]
    assert not model._infer_lock.locked()


@pytest.mark.asyncio
async def test_videoalign_reports_missing_named_prompt():
    model = SimpleNamespace(infer=AsyncMock())
    with pytest.raises(ValueError, match="VideoAlign requires reward_inputs.text"):
        await videoalign.compute_score(
            reward_model=model, batch=_batch(video=_video([0, 1])), fps=24, prompt_key="missing"
        )
    model.infer.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("scorer", [audiobox, desync])
async def test_new_audio_scorers_do_not_inherit_clap_rate_default(scorer):
    model = SimpleNamespace(infer=AsyncMock())
    with pytest.raises(KeyError, match="audio_sample_rate"):
        await scorer.compute_score(
            reward_model=model, solution_image=_video([0, 1]), fps=24, extra_info={"audio": torch.ones(16)}
        )
    model.infer.assert_not_awaited()


@lru_cache(maxsize=1)
def _diffusion_trainer_config_dict():
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    config_dir = str(Path(__file__).resolve().parents[3] / "verl_omni/trainer/config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        config = compose(config_name="diffusion_trainer")
    return OmegaConf.to_container(config, resolve=False)


def _make_av_manager(scorer: str, *, fps: object = "auto", required: bool = True):
    from omegaconf import OmegaConf

    from verl_omni.reward_loop.reward_manager.multi import MultiVisualRewardManager

    config = OmegaConf.create(_diffusion_trainer_config_dict())
    omegaconf_compatible = isinstance(fps, int | float | str | bool | list | dict) or fps is None
    entry: dict[str, object] = {
        "path": f"pkg://verl_omni.utils.reward_score.{scorer}",
        "name": "compute_score",
        "required": required,
        "audio_layout": "CT",
        "fps": fps if omegaconf_compatible else 24.0,
        "model": "av_model",
    }
    config.reward.reward_functions = OmegaConf.create({"av": entry})
    config.reward.reward_model.enable = False
    config.reward.models = OmegaConf.create({"av_model": {"backend": "native"}})
    manager = MultiVisualRewardManager(config, MagicMock(), compute_score=None)
    if not omegaconf_compatible:
        manager._sub_rewards[0]["extra_args"]["fps"] = fps
    logits = torch.zeros((2, 1, 21) if scorer == "desync" else (1, 3))
    if scorer == "desync":
        logits[:, :, 10] = 1.0
    model = SimpleNamespace(infer=AsyncMock(return_value=logits))
    manager.set_reward_executors(None, {"av_model": SimpleNamespace(reward_kwargs=lambda: {"reward_model": model})})
    return manager, model


def _make_legacy_video_dataproto(
    frames: torch.Tensor,
    extra_info: dict[str, object],
    *,
    with_audio: bool = False,
):
    from verl import DataProto

    non_tensors: dict[str, np.ndarray] = {
        "data_source": np.array(["av_ds"], dtype=object),
        "reward_model": np.array([{"ground_truth": "prompt"}], dtype=object),
        "media_kind": np.array(["video"], dtype=object),
        "extra_info": np.array([extra_info], dtype=object),
    }
    if with_audio:
        audio_arr = np.empty(1, dtype=object)
        audio_arr[0] = torch.ones(1, 1600)
        non_tensors["audio"] = audio_arr
        non_tensors["audio_sample_rate"] = np.array([16000], dtype=object)
    return DataProto.from_dict(tensors={"responses": frames.unsqueeze(0)}, non_tensors=non_tensors)


def _make_video_dataproto(frames: torch.Tensor, *, preview_fps: float, latent_primary: bool = False):
    from verl import DataProto

    video_artifact = MediaArtifact(MediaSpec("video", "decoded", "TCHW", fps=preview_fps), frames)
    audio_artifact = MediaArtifact(MediaSpec("audio", "decoded", "CT", sample_rate=16000), torch.ones(1, 1600))
    if latent_primary:
        latent = torch.zeros(4, 2, 2, 2, dtype=torch.float32)
        artifacts = {
            "video_latent": MediaArtifact(MediaSpec("video", "latent", "CTHW"), latent),
            "video": video_artifact,
            "audio": audio_artifact,
        }
        primary = "video_latent"
        response = latent
    else:
        artifacts = {"video": video_artifact, "audio": audio_artifact}
        primary = "video"
        response = frames
    fields = artifact_fields(artifacts, primary, "video")
    return DataProto.from_dict(
        tensors={
            "responses": response.unsqueeze(0),
            **{key: value.unsqueeze(0) for key, value in fields.items() if isinstance(value, torch.Tensor)},
        },
        non_tensors={
            "data_source": ["test"],
            "reward_model": [{"ground_truth": "a video"}],
            "extra_info": [{}],
            **{key: [value] for key, value in fields.items() if not isinstance(value, torch.Tensor)},
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("scorer", ["desync", "videoalign"])
@pytest.mark.parametrize(
    ("preview_fps", "expected_desync_frames"),
    [(12.5, 48), (16.0, 37), (24.0, 25), (25.0, 24)],
)
@pytest.mark.parametrize("latent_primary", [False, True])
async def test_fps_auto_resolves_preview_artifact_fps_through_manager(
    scorer: str,
    preview_fps: float,
    expected_desync_frames: int,
    latent_primary: bool,
):
    manager, model = _make_av_manager(scorer, fps="auto", required=True)
    frames = _video([255] * 24)
    data = _make_video_dataproto(frames, preview_fps=preview_fps, latent_primary=latent_primary)

    result = await manager.run_single(data)

    assert model.infer.await_count == 1
    assert math.isfinite(result["reward_score"])
    assert "reward/av/errors" not in result["reward_extra_info"]
    if scorer == "desync":
        prepared_video = model.infer.await_args.args[0]
        non_pad_frames = int((prepared_video[0, :, 0, 0, 0] > -1.0).sum().item())
        assert non_pad_frames == expected_desync_frames
    else:
        sampled_videos, prompts = model.infer.await_args.args
        assert prompts == ["a video"]
        assert sampled_videos[0].dtype == torch.uint8
        assert sampled_videos[0].shape == (24, 3, 2, 2)


@pytest.mark.asyncio
async def test_fps_auto_resolves_preview_fps_in_direct_scorers_with_latent_primary():
    latent_response = torch.zeros(4, 2, 2, 2, dtype=torch.float32)

    desync_frames = _video([255] * 8)
    desync_info = {
        "media_artifacts": {
            "video_latent": MediaArtifact(MediaSpec("video", "latent", "CTHW"), latent_response),
            "video": MediaArtifact(MediaSpec("video", "decoded", "TCHW", fps=12.5), desync_frames),
            "audio": MediaArtifact(MediaSpec("audio", "decoded", "CT", sample_rate=16000), torch.ones(1, 1600)),
        },
        "primary_artifact": "video_latent",
        "preview_artifact": "video",
    }
    desync_logits = torch.zeros(2, 1, 21)
    desync_logits[:, 0, 10] = 1.0
    desync_model = SimpleNamespace(infer=AsyncMock(return_value=desync_logits))
    desync_result = await desync.compute_score(
        reward_model=desync_model,
        solution_image=latent_response,
        extra_info=desync_info,
        fps="auto",
    )
    assert desync_result == {"score": pytest.approx(1.0)}
    prepared = desync_model.infer.await_args.args[0]
    assert int((prepared[0, :, 0, 0, 0] > -1.0).sum().item()) == 16

    align_frames = _video(range(8))
    align_info = {
        "media_artifacts": {
            "video_latent": MediaArtifact(MediaSpec("video", "latent", "CTHW"), latent_response),
            "video": MediaArtifact(MediaSpec("video", "decoded", "TCHW", fps=48.0), align_frames),
        },
        "primary_artifact": "video_latent",
        "preview_artifact": "video",
    }
    align_model = SimpleNamespace(infer=AsyncMock(return_value=torch.tensor([[3.0, 5.0, 7.0]])))
    align_result = await videoalign.compute_score(
        reward_model=align_model,
        solution_image=latent_response,
        ground_truth="video prompt",
        extra_info=align_info,
        fps="auto",
    )
    assert math.isfinite(align_result["score"])
    sampled_videos, _ = align_model.infer.await_args.args
    assert sampled_videos[0][:, 0, 0, 0].tolist() == [0, 2, 5, 7]

    resolved_tensor, resolved_fps = reward_utils.resolve_video_reward_tensor(latent_response, align_info, "auto")
    assert resolved_fps == pytest.approx(48.0)
    assert torch.equal(resolved_tensor, align_frames)
    assert torch.equal(reward_utils.video_reward_tensor(latent_response, align_info, "auto"), align_frames)


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_base", [{}, {"media_artifacts": None}])
@pytest.mark.parametrize(("fallback_fps", "expected_fps"), [(16.0, 16.0), (np.array(24.0, dtype=object), 24.0)])
async def test_fps_auto_falls_back_to_extra_info_fps_when_media_artifacts_absent(
    extra_base: dict[str, object],
    fallback_fps: object,
    expected_fps: float,
):
    frames = _video([255] * 8)
    tensor, resolved = reward_utils.resolve_video_reward_tensor(
        frames,
        {**extra_base, "fps": fallback_fps},
        "auto",
    )
    assert torch.equal(tensor, frames)
    assert resolved == pytest.approx(expected_fps)

    align_model = SimpleNamespace(infer=AsyncMock(return_value=torch.zeros((1, 3))))
    await videoalign.compute_score(
        reward_model=align_model,
        solution_image=frames,
        ground_truth="prompt",
        extra_info={**extra_base, "fps": fallback_fps},
        fps="auto",
    )
    align_model.infer.assert_awaited_once()

    desync_logits = torch.zeros(2, 1, 21)
    desync_logits[:, 0, 10] = 1.0
    desync_model = SimpleNamespace(infer=AsyncMock(return_value=desync_logits))
    legacy_audio = {"audio": torch.ones(1, 1600), "audio_sample_rate": 16000}
    await desync.compute_score(
        reward_model=desync_model,
        solution_image=frames,
        extra_info={**extra_base, "fps": fallback_fps, **legacy_audio},
        audio_layout="CT",
        fps="auto",
    )
    expected_desync_frames = 12 if expected_fps == 16.0 else 8
    assert int((desync_model.infer.await_args.args[0][0, :, 0, 0, 0] > -1.0).sum().item()) == expected_desync_frames

    for scorer in ("desync", "videoalign"):
        manager, model = _make_av_manager(scorer, fps="auto", required=True)
        legacy_sample = _make_legacy_video_dataproto(frames, {**extra_base, "fps": fallback_fps}, with_audio=True)
        result = await manager.run_single(legacy_sample)
        assert math.isfinite(result["reward_score"])
        model.infer.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("scorer_mod", [desync, videoalign])
@pytest.mark.parametrize(
    ("extra_info", "fps"),
    [
        ({}, "auto"),
        ({"media_artifacts": None}, "auto"),
        (
            {
                "media_artifacts": {
                    "image": MediaArtifact(
                        MediaSpec("image", "decoded", "CHW"),
                        torch.zeros(3, 4, 4, dtype=torch.uint8),
                    )
                },
                "preview_artifact": "image",
            },
            "auto",
        ),
        (
            {
                "media_artifacts": {
                    "image": MediaArtifact(
                        MediaSpec("image", "decoded", "CHW"),
                        torch.zeros(3, 4, 4, dtype=torch.uint8),
                    )
                },
                "preview_artifact": "image",
            },
            24.0,
        ),
        (
            {
                "media_artifacts": {
                    "video": MediaArtifact(MediaSpec("video", "decoded", "TCHW", fps=None), _video([0, 1]))
                },
                "preview_artifact": "video",
            },
            "auto",
        ),
        (
            {
                "media_artifacts": {
                    "video": MediaArtifact(MediaSpec("video", "decoded", "TCHW", fps=0), _video([0, 1]))
                },
                "preview_artifact": "video",
            },
            "auto",
        ),
        (
            {
                "media_artifacts": {
                    "video": MediaArtifact(MediaSpec("video", "decoded", "TCHW", fps=-1.0), _video([0, 1]))
                },
                "preview_artifact": "video",
            },
            "auto",
        ),
        (
            {
                "media_artifacts": {
                    "video": MediaArtifact(MediaSpec("video", "decoded", "TCHW", fps=float("nan")), _video([0, 1]))
                },
                "preview_artifact": "video",
            },
            "auto",
        ),
        (
            {
                "media_artifacts": {
                    "video": MediaArtifact(MediaSpec("video", "decoded", "TCHW", fps=float("inf")), _video([0, 1]))
                },
                "preview_artifact": "video",
            },
            "auto",
        ),
        (
            {
                "media_artifacts": {
                    "video": MediaArtifact(MediaSpec("video", "decoded", "TCHW", fps=True), _video([0, 1]))
                },
                "preview_artifact": "video",
            },
            "auto",
        ),
        (
            {
                "media_artifacts": {
                    "video": MediaArtifact(MediaSpec("video", "decoded", "TCHW", fps=24.0), _video([0, 1]))
                },
                "preview_artifact": "video",
            },
            16.0,
        ),
        ({"fps": 0}, "auto"),
        ({"fps": -1.0}, "auto"),
        ({"fps": float("nan")}, "auto"),
        ({"fps": float("inf")}, "auto"),
        ({"fps": True}, "auto"),
        ({"fps": np.array(True, dtype=object)}, "auto"),
    ],
)
async def test_video_fps_contract_errors_block_inference(scorer_mod, extra_info: dict[str, object], fps: float | str):
    frames = _video([0, 1])
    model = SimpleNamespace(infer=AsyncMock())
    with pytest.raises(ArtifactContractError):
        await scorer_mod.compute_score(
            reward_model=model,
            solution_image=frames,
            ground_truth="prompt",
            extra_info=extra_info,
            fps=fps,
        )
    model.infer.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("scorer", ["desync", "videoalign"])
async def test_conflicting_numeric_fps_raises_artifact_contract_error_even_when_optional(scorer: str):
    manager, model = _make_av_manager(scorer, fps=16.0, required=False)
    data = _make_video_dataproto(_video([255] * 4), preview_fps=24.0)
    with pytest.raises(ArtifactContractError, match="conflicts with preview FPS"):
        await manager.run_single(data)
    model.infer.assert_not_awaited()


def _make_cyclic_object_array() -> np.ndarray:
    a = np.empty(1, dtype=object)
    b = np.empty(1, dtype=object)
    a[0] = b
    b[0] = a
    return a


def _make_deep_object_array(leaf: object, depth: int = 150) -> np.ndarray:
    value: object = leaf
    for _ in range(depth):
        arr = np.empty(1, dtype=object)
        arr[0] = value
        value = arr
    return value


_INVALID_FPS_VALUES = [
    True,
    False,
    np.bool_(True),
    np.bool_(False),
    np.array(True),
    np.array([True]),
    torch.tensor(True),
    torch.tensor([True]),
    np.array([24.0, 25.0]),
    np.array([]),
    np.array(True, dtype=object),
    np.array([True], dtype=object),
    np.array([np.array(True, dtype=object)], dtype=object),
    _make_cyclic_object_array(),
    _make_deep_object_array(True, depth=150),
    np.ma.masked_array([24.0], mask=[True]),
    torch.tensor(24.0 + 0j),
    torch.tensor(24.0 + 5j),
    torch.tensor(24.0, device="meta"),
    torch.empty((), dtype=torch.bits8),
    torch.tensor([[24.0]]).to_sparse_csr(),
    torch.nested.nested_tensor([[24.0]]),
    np.array("auto"),
    np.array(["auto"]),
    np.array(["auto", "auto"]),
    ["auto"],
    b"auto",
    0,
    -1.0,
    float("nan"),
    float("inf"),
]


def test_deep_fps_conflict_and_clap_none_media_artifacts_raise_contract_error():
    from verl_omni.utils.reward_score import clap

    frames = _video([0, 1, 2, 3])
    deep_24 = _make_deep_object_array(24.0, depth=150)
    extra = {
        "media_artifacts": {
            "preview_video": MediaArtifact(MediaSpec("video", "decoded", "TCHW", fps=16.0), frames),
        },
        "preview_artifact": "preview_video",
    }
    with pytest.raises(ArtifactContractError, match="Video reward FPS=24.0 conflicts with preview FPS=16.0"):
        reward_utils.resolve_video_reward_tensor(frames, extra, deep_24)
    with pytest.raises(ArtifactContractError, match="CLAP decoded audio is absent"):
        clap._get_audio({"media_artifacts": None})


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_fps", _INVALID_FPS_VALUES)
async def test_fps_validation_rejects_bools_arrays_and_non_string_auto(bad_fps: object):
    frames = _video([0, 1, 2, 3])
    with pytest.raises(ValueError, match="fps must be finite and positive"):
        reward_utils.validate_positive_fps(bad_fps)
    with pytest.raises(ValueError, match="fps must be finite and positive"):
        reward_utils.resolve_video_reward_tensor(frames, {"fps": 24.0}, bad_fps)
    with pytest.raises(ArtifactContractError, match="fps='auto'"):
        reward_utils.resolve_video_reward_tensor(frames, {"fps": bad_fps}, "auto")

    for scorer_mod in (desync, videoalign):
        model = SimpleNamespace(infer=AsyncMock())
        with pytest.raises(ValueError, match="fps must be finite and positive"):
            await scorer_mod.compute_score(
                reward_model=model,
                solution_image=frames,
                ground_truth="prompt",
                extra_info={"fps": 24.0},
                fps=bad_fps,
            )
        model.infer.assert_not_awaited()

    data = _make_video_dataproto(frames, preview_fps=24.0)
    for scorer in ("desync", "videoalign"):
        manager, model = _make_av_manager(scorer, fps=bad_fps, required=False)
        with pytest.raises(ValueError, match="Invalid arguments.*av.*fps.*finite and positive"):
            await manager.run_single(data)
        model.infer.assert_not_awaited()

    bad_extra_sample = _make_legacy_video_dataproto(frames, {"fps": bad_fps})
    opt_manager, opt_model = _make_av_manager("videoalign", fps="auto", required=False)
    with pytest.raises(ArtifactContractError, match="fps='auto'"):
        await opt_manager.run_single(bad_extra_sample)
    opt_model.infer.assert_not_awaited()
