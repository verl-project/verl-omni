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

"""Image/video conversion helpers shared by reward scoring and trainer output paths."""

import base64
import math
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from io import BytesIO
from numbers import Real
from typing import Any

import numpy as np
import torch
from PIL import Image


@lru_cache
def resolve_prompt_builder(spec: str) -> Callable:
    """Resolve a ``pkg://<module>.<function>`` prompt builder spec."""
    if not isinstance(spec, str) or not spec.startswith("pkg://"):
        raise ValueError(f"Prompt builder spec must start with 'pkg://', got {spec!r}")
    module_name, separator, object_name = spec.removeprefix("pkg://").rpartition(".")
    if not separator or not module_name or not object_name:
        raise ValueError(f"Prompt builder spec must be 'pkg://<module>.<function>', got {spec!r}")
    try:
        from verl.utils.misc.import_utils import load_extern_object

        builder = load_extern_object(f"pkg://{module_name}", object_name)
    except Exception as error:
        raise ValueError(f"Failed to load prompt builder from {spec!r}: {error}") from error
    if not callable(builder):
        raise ValueError(f"Prompt builder from {spec!r} is not callable")
    return builder


def audio_info_from_batch(extra_info: dict | None, batch, *, scorer: str) -> dict:
    """Use a single sample's decoded audio/rate in preference to extra_info."""
    info = dict(extra_info or {})
    if batch is None:
        return info
    if len(batch) != 1:
        raise ValueError(f"{scorer} scoring requires exactly one sample.")
    item = batch[0]
    for key in ("audio", "audio_sample_rate", "audio_layout"):
        if key in item.batch:
            info[key] = item.batch[key]
        elif key in item.non_tensor_batch:
            info[key] = item.non_tensor_batch[key]
    return info


def get_audio(extra_info: dict, *, audio_layout: str | None = None) -> tuple[torch.Tensor, int]:
    """Normalize decoded audio to CPU mono samples and return its source rate."""
    if extra_info.get("media_artifacts") is not None:
        from verl_omni.protocol.rollout_media import ArtifactContractError, select_artifact

        artifact = select_artifact(
            extra_info["media_artifacts"], name="audio", modality="audio", representation="decoded"
        )
        if artifact.spec.layout != "CT" or audio_layout not in (None, "CT"):
            raise ArtifactContractError(f"Audio rewards require canonical CT audio, got {artifact.spec.layout}")
        waveform = artifact.data.detach().float().cpu().mean(dim=0)
        if not torch.isfinite(waveform).all():
            raise ArtifactContractError("Audio rewards require finite decoded audio samples")
        return waveform, artifact.spec.sample_rate
    audio = extra_info.get("audio")
    if audio is None:
        raise KeyError("Audio reward requires decoded audio in extra_info['audio'].")
    if isinstance(audio, np.ndarray) and audio.dtype == object:
        audio = np.asarray(audio, dtype=np.float32)
    audio = torch.as_tensor(audio).detach().float().cpu()
    if audio.numel() == 0 or not torch.isfinite(audio).all():
        raise ValueError("Audio reward requires non-empty audio containing only finite samples.")
    declared_layout = extra_info.get("audio_layout")
    if audio_layout is not None and declared_layout is not None and audio_layout != declared_layout:
        raise ValueError("Conflicting audio_layout in scorer config and extra_info.")
    layout = audio_layout if audio_layout is not None else declared_layout
    if layout not in (None, "T", "CT"):
        raise ValueError("Audio layout must be 'T' or 'CT'; channels-last audio is not supported.")
    while audio.ndim > 2 and audio.shape[0] == 1:
        audio = audio[0]
    if audio.ndim == 2:
        if layout != "CT":
            raise ValueError("Two-dimensional audio requires explicit audio_layout='CT' for shape (C, T).")
        audio = audio.mean(dim=0)
    elif audio.ndim != 1:
        raise ValueError(f"Expected audio shape (T,) or (C,T), got {tuple(audio.shape)}.")
    sample_rate = extra_info.get("audio_sample_rate")
    if isinstance(sample_rate, torch.Tensor):
        if sample_rate.numel() != 1:
            raise ValueError("Audio sample rate must be a scalar positive integer.")
        sample_rate = sample_rate.item()
    if isinstance(sample_rate, np.ndarray) and sample_rate.size == 1:
        sample_rate = sample_rate.item()
    if sample_rate is None:
        raise KeyError("Audio reward requires extra_info['audio_sample_rate'].")
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, Real)
        or not math.isfinite(sample_rate)
        or sample_rate <= 0
        or sample_rate != int(sample_rate)
    ):
        raise ValueError("Audio sample rate must be a scalar positive integer.")
    return audio, int(sample_rate)


def resample_audio(waveform: torch.Tensor, source_rate: int, target_rate: int) -> torch.Tensor:
    """Resample one mono waveform, leaving matching rates untouched."""
    if source_rate == target_rate:
        return waveform
    import torchaudio.functional as audio_functional

    return audio_functional.resample(waveform.unsqueeze(0), orig_freq=source_rate, new_freq=target_rate).squeeze(0)


def load_torch_state_dict(path: str):
    """Load tensor-only weights, including legacy torch.save files without mmap."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as exc:
        if "mmap can only be used with files saved with" not in str(exc):
            raise
        return torch.load(path, map_location="cpu", weights_only=True)


def normalize_video_tensor(video: torch.Tensor) -> torch.Tensor:
    """Validate canonical RGB uint8 TCHW; layout conversion belongs to the adapter."""
    if not isinstance(video, torch.Tensor) or video.dtype != torch.uint8:
        dtype = video.dtype if isinstance(video, torch.Tensor) else type(video)
        raise ValueError(f"Expected a uint8 video tensor, got {dtype}")
    if video.ndim != 4:
        raise ValueError(f"Expected an RGB video tensor with shape [T, 3, H, W], got {tuple(video.shape)}")

    if video.shape[1] != 3 or any(size <= 0 for size in video.shape):
        raise ValueError(f"Expected a nonempty RGB video with shape [T, 3, H, W], got {tuple(video.shape)}")
    return video


def visual_reward_frames(solution_image, extra_info: dict, frame_interval: int = 1) -> torch.Tensor:
    """Select decoded visual media and return NCHW frames using declared modality, never rank."""
    from verl_omni.protocol.rollout_media import PREVIEW_ARTIFACT, ArtifactContractError, MediaArtifact, MediaSpec

    if isinstance(frame_interval, bool) or not isinstance(frame_interval, int) or frame_interval < 1:
        raise ValueError("frame_interval must be a positive integer")
    artifacts = extra_info.get("media_artifacts")
    if artifacts is not None:
        name = extra_info.get(PREVIEW_ARTIFACT)
        if name not in artifacts:
            raise ArtifactContractError(
                f"Decoded preview artifact={name!r} is absent; cannot score latent responses as pixels"
            )
        artifact = artifacts[name]
    else:
        kind = extra_info.get("media_kind")
        if kind not in ("image", "video"):
            raise ArtifactContractError("Visual rewards require named artifacts or an explicit media_kind")
        artifact = MediaArtifact(
            MediaSpec(kind, "decoded", "CHW" if kind == "image" else "TCHW", fps=extra_info.get("fps")),
            solution_image,
        )
    try:
        artifact.validate(context="visual reward", name="preview")
    except (TypeError, ValueError) as error:
        raise ArtifactContractError(str(error)) from error
    expected_layout = {"image": "CHW", "video": "TCHW"}.get(artifact.spec.modality)
    if artifact.spec.representation != "decoded" or artifact.spec.layout != expected_layout:
        raise ArtifactContractError(f"Visual rewards require canonical decoded media, got {artifact.spec}")
    if artifact.spec.modality == "image":
        return artifact.data.unsqueeze(0)
    return artifact.data[::frame_interval]


def image_tensor_to_pil(image: torch.Tensor, alpha_background: tuple[int, int, int] | None = None) -> Image.Image:
    """Convert canonical uint8 CHW pixels to RGB, optionally compositing alpha."""
    from verl_omni.protocol.rollout_media import MediaArtifact, MediaSpec

    MediaArtifact(MediaSpec("image", "decoded", "CHW"), image).validate(context="PIL conversion", name="image")
    array = image.detach().permute(1, 2, 0).cpu().numpy()
    if image.shape[0] == 1:
        array = array[:, :, 0]
    result = Image.fromarray(array)
    if result.mode == "RGBA" and alpha_background is not None:
        background = Image.new("RGB", result.size, alpha_background)
        background.paste(result, mask=result.getchannel("A"))
        return background
    return result.convert("RGB")


def is_reward_applicable_key(key: str) -> bool:
    return key.startswith("reward/") and key.endswith("/applicable") and len(key) > len("reward/") + len("/applicable")


def is_reward_errors_key(key: str) -> bool:
    return key.startswith("reward/") and key.endswith("/errors") and len(key) > len("reward/") + len("/errors")


def reward_extra_default_value(key: str) -> Any:
    if is_reward_applicable_key(key):
        return True
    if is_reward_errors_key(key):
        return 0.0
    return None


def to_reward_extra_column(values: Sequence[Any]) -> np.ndarray:
    if isinstance(values, np.ndarray) and values.ndim == 1:
        return values.copy()
    items = list(values)
    try:
        array = np.array(items)
    except ValueError:
        array = None
    if array is not None and array.ndim == 1:
        return array
    object_array = np.empty(len(items), dtype=object)
    for index, item in enumerate(items):
        object_array[index] = item
    return object_array


def build_reward_extra_batch(
    reward_extra_infos: Sequence[Mapping[str, Any]],
    *,
    sorted_keys: bool = False,
) -> tuple[list[str], dict[str, np.ndarray]]:
    keys = list(dict.fromkeys(key for info in reward_extra_infos for key in info))
    if sorted_keys:
        keys.sort()
    columns: dict[str, np.ndarray] = {}
    for key in keys:
        default_val = reward_extra_default_value(key)
        values = [
            default_val if default_val is not None and info.get(key) is None else info.get(key)
            for info in reward_extra_infos
        ]
        columns[key] = to_reward_extra_column(values)
    return keys, columns


def is_scalar_reward_number(value: Any) -> bool:
    return not isinstance(value, bool | np.bool_) and isinstance(value, int | float | np.number)


def reduce_ar_trace_values(
    values: Sequence[Any],
    *,
    key: str | None = None,
) -> Any:
    default_val = reward_extra_default_value(key) if key is not None else None
    items = [default_val if value is None else value for value in values] if default_val is not None else list(values)
    observed = [value for value in items if value is not None]
    if not observed:
        return None
    if all(is_scalar_reward_number(value) for value in observed):
        return float(sum(float(value) for value in observed) / len(observed))
    if all(isinstance(value, bool | np.bool_) for value in observed):
        bools = [bool(value) for value in observed]
        if all(value == bools[0] for value in bools):
            return bools[0]
        return float(sum(bools) / len(bools))
    return observed[0]


def _format_fps(fps: object) -> str:
    try:
        return repr(fps)
    except Exception:
        return f"<{type(fps).__name__}>"


def validate_positive_fps(fps: object) -> float:
    """Validate and coerce an explicit video FPS to a finite positive float."""
    raw_fps = fps
    seen: set[int] = set()
    while isinstance(fps, np.ndarray):
        if (
            isinstance(fps, np.ma.MaskedArray)
            or fps.dtype.kind not in ("i", "u", "f", "U", "O")
            or fps.size != 1
            or id(fps) in seen
        ):
            raise ValueError(f"Video reward fps must be finite and positive, got {_format_fps(raw_fps)}.")
        seen.add(id(fps))
        fps = fps.item()
    if isinstance(fps, torch.Tensor):
        try:
            valid_tensor = (
                fps.dtype != torch.bool and not fps.is_complex() and fps.device.type != "meta" and fps.numel() == 1
            )
            if valid_tensor:
                fps = fps.item()
        except (TypeError, ValueError, OverflowError, RuntimeError) as exc:
            raise ValueError(f"Video reward fps must be finite and positive, got {_format_fps(raw_fps)}.") from exc
        if not valid_tensor:
            raise ValueError(f"Video reward fps must be finite and positive, got {_format_fps(raw_fps)}.")
    if isinstance(fps, bool | np.bool_ | np.timedelta64 | np.datetime64) or not isinstance(fps, Real | str):
        raise ValueError(f"Video reward fps must be finite and positive, got {_format_fps(raw_fps)}.")
    try:
        numeric_fps = float(fps)
    except (TypeError, ValueError, OverflowError, RuntimeError) as exc:
        raise ValueError(f"Video reward fps must be finite and positive, got {_format_fps(raw_fps)}.") from exc
    if not math.isfinite(numeric_fps) or numeric_fps <= 0:
        raise ValueError(f"Video reward fps must be finite and positive, got {_format_fps(raw_fps)}.")
    return numeric_fps


def _require_legacy_video_media_kind(extra_info: dict) -> None:
    from verl_omni.protocol.rollout_media import ArtifactContractError

    media_kind = extra_info.get("media_kind")
    if isinstance(media_kind, np.ndarray) and not isinstance(media_kind, np.ma.MaskedArray) and media_kind.ndim == 0:
        media_kind = media_kind.item()
    if media_kind is not None and (not isinstance(media_kind, str) or media_kind != "video"):
        raise ArtifactContractError(f"Video reward requires media_kind='video', got {_format_fps(media_kind)}")


def resolve_video_reward_tensor(
    solution_image: torch.Tensor,
    extra_info: dict,
    fps: float | str,
) -> tuple[torch.Tensor, float]:
    """Select a decoded video tensor and resolve its frame rate, supporting ``fps='auto'``."""
    from verl_omni.protocol.rollout_media import ArtifactContractError, select_artifact

    artifacts = extra_info.get("media_artifacts")
    if isinstance(fps, str) and fps == "auto":
        if artifacts is not None:
            artifact = select_artifact(
                artifacts,
                name=extra_info.get("preview_artifact"),
                modality="video",
                representation="decoded",
            )
            try:
                resolved_fps = float(artifact.spec.fps)
            except OverflowError as exc:
                raise ArtifactContractError(
                    f"Video reward fps='auto' requires float-representable preview FPS, "
                    f"got {_format_fps(artifact.spec.fps)}"
                ) from exc
            return visual_reward_frames(solution_image, extra_info), resolved_fps
        _require_legacy_video_media_kind(extra_info)
        fallback_fps = extra_info.get("fps")
        try:
            resolved_fps = validate_positive_fps(fallback_fps)
        except ValueError as exc:
            raise ArtifactContractError(
                f"Video reward fps='auto' requires decoded video artifact FPS or extra_info['fps'], "
                f"got {_format_fps(fallback_fps)}"
            ) from exc
        return solution_image, resolved_fps

    numeric_fps = validate_positive_fps(fps)
    if artifacts is None:
        _require_legacy_video_media_kind(extra_info)
        return solution_image, numeric_fps

    artifact = select_artifact(
        artifacts,
        name=extra_info.get("preview_artifact"),
        modality="video",
        representation="decoded",
    )
    if artifact.spec.fps != numeric_fps:
        raise ArtifactContractError(f"Video reward FPS={numeric_fps} conflicts with preview FPS={artifact.spec.fps}")
    return visual_reward_frames(solution_image, extra_info), numeric_fps


def video_reward_tensor(solution_image: torch.Tensor, extra_info: dict, fps: float | str) -> torch.Tensor:
    """Select a decoded video tensor, validating explicit FPS or resolving ``fps='auto'``."""
    video, _ = resolve_video_reward_tensor(solution_image, extra_info, fps)
    return video


def video_tensor_to_pil_frames(video: torch.Tensor) -> list[Image.Image]:
    """Convert a normalized RGB uint8 video tensor to PIL frames.

    PIL (not NumPy) frames avoid ``export_to_video`` rescaling already-uint8 input
    by 255, which would invert colors modulo 256.
    """
    video = normalize_video_tensor(video)
    frames = video.detach().permute(0, 2, 3, 1).to(device="cpu").contiguous().numpy()
    return [Image.fromarray(frame) for frame in frames]


def pil_image_to_base64(image: Image.Image) -> str:
    """Convert a PIL Image to a base64-encoded data URI string.

    Args:
        image: The PIL Image to convert.

    Returns:
        A base64-encoded PNG data URI string (e.g. ``data:image/png;base64,...``).
    """
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    encoded_image_text = base64.b64encode(buffered.getvalue()).decode("utf-8")
    base64_image = f"data:image/png;base64,{encoded_image_text}"
    return base64_image
