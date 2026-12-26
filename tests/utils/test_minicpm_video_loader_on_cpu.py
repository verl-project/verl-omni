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
"""CPU tests for the MiniCPM-o video loader (decode, uniform sampling, metadata)."""

from __future__ import annotations

import importlib.util
import unittest

import numpy as np
import pytest

pytest.importorskip("av")

_STACK_MISSING = importlib.util.find_spec("verl") is None or importlib.util.find_spec("vllm_omni") is None


def _load_stack_module(name: str):
    """Import a verl_omni module, skipping the test when the stack is absent."""
    if _STACK_MISSING:
        raise unittest.SkipTest("requires the verl_omni dependency stack")
    return importlib.import_module(name)


_dataset_module = _load_stack_module("verl_omni.utils.dataset.omni_rl_datasets")
MINICPM_VIDEO_DEFAULT_FPS = _dataset_module.MINICPM_VIDEO_DEFAULT_FPS
MINICPM_VIDEO_MAX_FRAMES = _dataset_module.MINICPM_VIDEO_MAX_FRAMES
_load_minicpm_media = _dataset_module._load_minicpm_media
load_minicpm_video = _dataset_module.load_minicpm_video


@pytest.fixture(scope="module")
def synthetic_clip(tmp_path_factory):
    """A 4-second, 8-fps clip (32 frames) where every frame carries its index."""
    import av

    root = tmp_path_factory.mktemp("clips")
    path = root / "clip.mp4"
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=8)
        stream.width = 8
        stream.height = 8
        stream.pix_fmt = "yuv420p"
        for i in range(32):
            frame[:] = (i * 7) % 255  # lossy codecs survive this constant-frame signal
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return str(path)


def test_load_minicpm_video_samples_uniformly(synthetic_clip):
    frames, meta = load_minicpm_video({"type": "video", "video": synthetic_clip})
    # 32 frames at 8 fps = 4s; fps=1.0 samples 4 frames; the cap stays unused.
    assert frames.shape == (4, 8, 8, 3) and frames.dtype == np.uint8
    assert meta["fps"] == MINICPM_VIDEO_DEFAULT_FPS
    assert meta["total_num_frames"] == 32
    assert meta["duration"] == pytest.approx(4.0)
    assert len(meta["frames_indices"]) == 4
    # Round-to-nearest uniform indices over [0, 31]: both clip ends are kept.
    assert meta["frames_indices"][0] == 0
    assert meta["frames_indices"][-1] == 31
    # Every sampled frame maps to a real decoded frame (constant i*7, with the
    # lossy codec's rounding margin).
    for frame, index in zip(frames, meta["frames_indices"], strict=False):
        assert int(frame[0, 0, 0]) == pytest.approx((index * 7) % 255, abs=8)


def test_load_minicpm_video_respects_max_frames_cap(synthetic_clip):
    frames, meta = load_minicpm_video({"type": "video", "video": synthetic_clip, "max_frames": 2})
    assert frames.shape[0] == 2
    assert meta["fps"] == 1.0
    # The cap binds the sampled count to the source's two ends.
    assert meta["frames_indices"] == [0, 31]


def test_load_minicpm_video_honors_block_fps(synthetic_clip):
    frames, meta = load_minicpm_video({"type": "video", "video": synthetic_clip, "fps": 4.0})
    assert frames.shape[0] == min(MINICPM_VIDEO_MAX_FRAMES, round(4.0 * 4.0))
    assert meta["fps"] == 4.0


@pytest.mark.parametrize(
    "block",
    [
        {"type": "video", "video": "x.mp4", "fps": 0},
        {"type": "video", "video": "x.mp4", "fps": -1.5},
        {"type": "video", "video": "x.mp4", "fps": "fast"},
        {"type": "video", "video": "x.mp4", "max_frames": 0},
        {"type": "video", "video": "x.mp4", "max_frames": 65},  # above the engine's 64-frame limit
    ],
)
def test_load_minicpm_video_rejects_invalid_sampling_options(block):
    with pytest.raises(ValueError):
        load_minicpm_video(block)


def test_load_minicpm_media_routes_video_blocks_to_the_video_stream(synthetic_clip):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": synthetic_clip},
                {"type": "text", "text": "What happens?"},
            ],
        }
    ]
    images, videos, audios = _load_minicpm_media(messages, sampling_rate=16000)
    assert images == [] and audios == []
    assert len(videos) == 1
    frames, meta = videos[0]
    assert frames.shape == (4, 8, 8, 3)
    assert meta["total_num_frames"] == 32


def test_load_minicpm_media_keeps_audio_rows_unchanged(tmp_path):
    import soundfile as sf

    wav = tmp_path / "clip.wav"
    sf.write(str(wav), np.zeros(1600, dtype=np.float32), 16000)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": str(wav)},
                {"type": "text", "text": "What song?"},
            ],
        }
    ]
    images, videos, audios = _load_minicpm_media(messages, sampling_rate=16000)
    assert images == [] and videos == []
    assert len(audios) == 1
    assert audios[0].shape[-1] == 1600  # already a hop multiple: pad is a no-op
    assert _dataset_module.pad_audio_to_hop_multiple(audios[0]).shape[-1] == 1600


def test_read_video_frames_keeps_only_the_wanted_positions(synthetic_clip):
    from verl_omni.utils.dataset.omni_rl_datasets import _read_video_frames

    frames, total = _read_video_frames(synthetic_clip, wanted_indices={0, 10, 31})
    assert total == 32
    assert frames.shape == (3, 8, 8, 3)  # only the wanted positions materialize
    assert int(frames[0][0, 0, 0]) == pytest.approx(0, abs=8)
    assert int(frames[1][0, 0, 0]) == pytest.approx(70, abs=8)
    assert int(frames[2][0, 0, 0]) == pytest.approx(217, abs=8)


def test_loader_decodes_only_the_sampled_frames(synthetic_clip):
    # The sampled loader path never materializes the full clip: whatever the
    # container declares, only `target` frames come out.
    frames, meta = load_minicpm_video({"type": "video", "video": synthetic_clip, "fps": 2.0})
    assert frames.shape[0] == 8  # 4s at 2 fps
    assert meta["total_num_frames"] == 32


def test_fast_fps_repeats_sampled_positions(synthetic_clip):
    # fps above the source clock asks for more samples than the clip holds:
    # positions repeat, and the loader rebuilds the sampled array from the
    # retained frames so the repeats come back as repeated frames.
    frames, meta = load_minicpm_video({"type": "video", "video": synthetic_clip, "fps": 16.0, "max_frames": 64})
    assert frames.shape[0] == len(meta["frames_indices"]) == 64
    assert meta["frames_indices"][0] == 0
    assert meta["frames_indices"][-1] == 31
    # Adjacent repeated positions render identical frames.
    assert np.array_equal(frames[0], frames[1]) or meta["frames_indices"][0] != meta["frames_indices"][1]
