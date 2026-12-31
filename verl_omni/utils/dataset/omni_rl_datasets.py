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
"""Audio-aware RL dataset utilities for omni-modal training."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from omegaconf import DictConfig
from verl.utils.dataset.rl_dataset import RLHFDataset

__all__ = [
    "MiniCPMORLHFDataset",
    "QwenOmniRLHFDataset",
    "load_minicpm_video",
    "pad_audio_to_hop_multiple",
]

# Uniform frame sampling defaults, mirroring the AVQA video preset's fps=1.0 /
# max_frames=32. The engine caps video at 64 frames (_MAX_FRAMES_PER_VIDEO);
# staying at or below 32 keeps a one-frame-per-second clip inside the budget
# for prompts up to ~30 seconds.
MINICPM_VIDEO_DEFAULT_FPS = 1.0
MINICPM_VIDEO_MAX_FRAMES = 32


class QwenOmniRLHFDataset(RLHFDataset):
    """Adapt Qwen's multimodal media loader to verl's RL dataset interface.

    verl turns parquet media columns into structured messages. Qwen's
    ``process_mm_info`` then resolves image/audio/video paths into the media
    objects expected by the Qwen3-Omni processor and vLLM-Omni rollout.
    """

    @classmethod
    def _process_multi_modal_info(
        cls,
        messages: list[dict],
        image_patch_size: int,
        config: DictConfig | dict | None,
    ) -> tuple[list[Any] | None, list[Any] | None, list[Any] | None]:
        from qwen_omni_utils import process_mm_info

        # Qwen returns (audios, images, videos); verl expects
        # (images, videos, audios). AVQA uses a standalone audio track rather
        # than extracting audio from a video.
        audios, images, videos = process_mm_info(messages, use_audio_in_video=False)
        # vllm-omni pads audio to a hop multiple before feature extraction while
        # the HF side drops the tail frame; pad first so both sides expand the
        # prompt to the same audio token count.
        if audios is not None:
            audios = [pad_audio_to_hop_multiple(a) for a in audios]
        return images, videos, audios


class MiniCPMORLHFDataset(RLHFDataset):
    """MiniCPM-o media loader for verl's RL dataset interface.

    Walks the same structured content blocks verl builds from ``<image>`` /
    ``<video>`` / ``<audio>`` parquet markers (no Qwen dependency) and loads RGB
    images, uniformly-sampled video frames (THWC uint8 + sampling metadata),
    and 16kHz mono waveforms — the formats MiniCPMO's processor and
    vLLM-Omni's MiniCPM input mapper accept.
    """

    @classmethod
    def _process_multi_modal_info(
        cls,
        messages: list[dict],
        image_patch_size: int,
        config: DictConfig | dict | None,
    ) -> tuple[list[Any] | None, list[Any] | None, list[Any] | None]:
        mm_kwargs = dict(config or {}).get("mm_processor_kwargs") or {}
        sampling_rate = mm_kwargs.get("sampling_rate")
        # 16000 Hz is MiniCPM-o's Whisper rate; decoding at another rate would
        # desync the waveform from the mel frames the processor expects.
        sampling_rate = 16000 if sampling_rate is None else int(sampling_rate)
        images, videos, audios = _load_minicpm_media(messages, sampling_rate)
        # vllm-omni pads audio to a hop multiple before feature extraction while
        # the HF side drops the tail frame; pad first so both sides expand the
        # prompt to the same audio token count.
        # Empty media → None: verl's agent loop forwards empty lists as present-but-empty
        # streams, which would route text-only rows through the engine's zero-item media path.
        return images or None, videos or None, [pad_audio_to_hop_multiple(a) for a in audios] or None


def pad_audio_to_hop_multiple(audio: np.ndarray, hop_length: int = 160) -> np.ndarray:
    """Zero-pad audio to a multiple of ``hop_length`` (no-op when already aligned).

    160 is Whisper's mel-frame stride at 16kHz; keep it in sync with the feature
    extractor's hop_length so actor recompute and vllm-omni rollout frame audio
    identically.
    """
    pad_length = -audio.shape[-1] % hop_length
    if pad_length:
        return np.pad(audio, (0, pad_length))
    return audio


def _media_ref(block: dict, kind: str) -> str:
    """Path/URL inside one media content block; fails closed when it carries none."""
    ref = block.get(kind) or block.get(f"{kind}_url")
    if isinstance(ref, dict):  # verl's image blocks may nest the path under "url"
        ref = ref.get("url")
    if ref is None:
        raise ValueError(f"MiniCPM {kind} block has no path: {block!r}")
    return ref


def _load_minicpm_audio(path: str, sampling_rate: int) -> np.ndarray:
    """Load one audio clip as float32 mono at ``sampling_rate``."""
    import soundfile as sf

    wav, source_rate = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if source_rate != sampling_rate:
        import torch
        import torchaudio.functional as audio_f

        wav = audio_f.resample(torch.from_numpy(wav), orig_freq=source_rate, new_freq=sampling_rate).numpy()
    return np.ascontiguousarray(wav, dtype=np.float32)


def load_minicpm_video(
    block: dict,
    *,
    default_fps: float = MINICPM_VIDEO_DEFAULT_FPS,
    max_frames: int = MINICPM_VIDEO_MAX_FRAMES,
) -> tuple[np.ndarray, dict]:
    """Decode one video block into uniformly-sampled RGB frames plus metadata.

    The frames come back as one ``(T, H, W, 3)`` uint8 array — the
    ``HfVideoItem`` ndarray form vLLM-Omni's MiniCPM video input accepts — and
    the metadata records the sampling clock (sampled fps, frame indices,
    duration) so downstream code can reproduce the timing.

    Args:
        block: One verl video content block: ``{"type": "video", "video": path,
            "fps": ..., "max_frames": ...}``. ``fps`` / ``max_frames`` override
            the defaults per block, mirroring the Qwen3 AVQA video preset.
        default_fps: Frames per second to sample when the block sets none.
        max_frames: Frame cap when the block sets none; must stay at or below
            the engine's 64-frame limit.

    Returns:
        ``(frames, metadata)`` — the sampled THWC uint8 frames and their clock.
    """

    path = _media_ref(block, "video")
    fps = block.get("fps", default_fps)
    try:
        fps = float(fps)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"MiniCPM video block has a non-numeric fps {block.get('fps')!r}.") from exc
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"MiniCPM video fps must be a positive finite number, got {fps}.")
    cap = block.get("max_frames", max_frames)
    if isinstance(cap, bool) or not isinstance(cap, int):
        raise ValueError(f"MiniCPM video block has a non-integer max_frames {block.get('max_frames')!r}.")
    if cap <= 0 or cap > 64:
        raise ValueError(f"MiniCPM video max_frames must be in [1, 64] (the engine's frame limit), got {cap}.")

    source_fps, declared_total = _probe_video(path)
    if source_fps <= 0 or not math.isfinite(source_fps):
        raise ValueError(f"MiniCPM video has no decodable frame stream: {path}")
    # A container that declares no frame count gets one bounded counting pass
    # (frames stream through without being retained), so the sampling plan is
    # never built on a guess and the memory stays at the sampled budget.
    total = declared_total or _count_video_frames(path)
    if total <= 0:
        raise ValueError(f"MiniCPM video has no decodable frame stream: {path}")
    duration = total / source_fps
    target = min(cap, max(1, round(duration * fps)))
    # Round-to-nearest indices over the full clip keep the sampled clock exact:
    # every sampled frame maps to a real source frame, and the first/last
    # frames of the clip are always included. A fast fps can repeat a position,
    # so the sampled array is rebuilt from the kept frames positionally.
    indices = np.linspace(0, total - 1, target).round().astype(np.int64)
    wanted = set(indices.tolist())
    kept, decoded_total = _read_video_frames(path, wanted)
    if decoded_total < total or len(kept) != len(wanted):
        # The container over-declared, or a wanted position never decoded.
        raise ValueError(f"MiniCPM video has no decodable frame stream: {path}")
    order = sorted(wanted)
    position = {source_index: slot for slot, source_index in enumerate(order)}
    frames = kept[[position[int(index)] for index in indices]]
    metadata = {
        "fps": fps,
        "total_num_frames": decoded_total,
        "frames_indices": indices.tolist(),
        "duration": duration,
    }
    return frames, metadata


def _probe_video(path: str) -> tuple[float, int]:
    """Read the stream's fps and declared frame count without decoding.

    Returns:
        ``(fps, total)`` — the source clock and the container's declared frame
        count (``0`` when the container does not declare one).
    """
    import av

    with av.open(path) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.base_rate
        fps = float(rate) if rate else 0.0
        total = int(stream.frames or 0)
    return fps, total


def _count_video_frames(path: str) -> int:
    """Decode the clip once, counting frames without retaining any."""
    import av

    with av.open(path) as container:
        stream = container.streams.video[0]
        return sum(1 for _ in container.decode(stream))


def _read_video_frames(path: str, wanted_indices: set[int]) -> tuple[np.ndarray, int]:
    """Decode the video, keeping only the wanted source frames.

    PyAV is the decode backend: it ships with the usual verl-omni GPU
    environment (a diffusers dependency), and unlike torchvision it keeps a
    stable video API across builds. Frames materialize one at a time inside
    the decode loop, and only the selected ones are retained — a long
    high-resolution clip cannot balloon worker memory past the sampled
    budget the way a full decode-then-index pass would.

    Args:
        path: The video file.
        wanted_indices: Source-frame positions to keep (any order; the kept
            array comes back in decode order, i.e. ascending). Callers derive
            the sampling plan from the container's frame count, so this is
            always a set of positions, never ``None``.

    Returns:
        ``(frames, total)`` — the kept frames stacked as ``(T, H, W, 3)``
        uint8 and the clip's true decoded frame count.
    """
    import av

    with av.open(path) as container:
        stream = container.streams.video[0]
        kept: list[np.ndarray] = []
        total = 0
        for frame in container.decode(stream):
            if total in wanted_indices:
                kept.append(frame.to_ndarray(format="rgb24"))
            total += 1
    if not kept:
        return np.zeros((0, 0, 0, 3), dtype=np.uint8), total
    return np.stack(kept), total


def _load_minicpm_media(messages: list[dict], sampling_rate: int) -> tuple[list[Any], list[Any], list[Any]]:
    """Load one sample's images, video frames, and waveforms from verl's content blocks."""
    from PIL import Image

    images: list[Any] = []
    videos: list[Any] = []
    audios: list[Any] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if (kind == "image" and videos) or (kind == "video" and images):
                raise ValueError(
                    "MiniCPM-o requests cannot mix real images with video frames: both expand to image "
                    "spans the engine-slot collapse cannot tell apart. Use image-only or video-only rows."
                )
            if kind == "image":
                if isinstance(block.get("image"), Image.Image):  # verl decodes inline-bytes rows itself
                    images.append(block["image"].convert("RGB"))
                    continue
                with Image.open(_media_ref(block, "image")) as image:  # convert() returns a new image; close the handle
                    images.append(image.convert("RGB"))
            elif kind == "audio":
                audios.append(_load_minicpm_audio(_media_ref(block, "audio"), sampling_rate))
            elif kind == "video":
                videos.append(load_minicpm_video(block))
    return images, videos, audios
