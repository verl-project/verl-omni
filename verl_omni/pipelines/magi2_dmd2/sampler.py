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
"""Dual-shift Euler schedule, seeded noise, and score-timestep sampling for MAGI-2."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch

__all__ = [
    "Magi2EulerSchedule",
    "Magi2Scheduler",
    "apply_flow_shift",
    "sample_noise",
    "sample_score_timesteps",
    "shifted_schedule",
]


def apply_flow_shift(u: torch.Tensor, shift: float) -> torch.Tensor:
    """Map uniform flow time ``u`` in ``[0, 1]`` through ``shift * u / (1 + (shift - 1) * u)``."""
    u_f = u.float()
    return shift * u_f / (1.0 + (shift - 1.0) * u_f)


def shifted_schedule(steps: int, shift: float) -> torch.Tensor:
    """Return ``steps + 1`` shifted timesteps from ``1.0`` down to ``0.0``."""
    if steps <= 0:
        raise ValueError(f"MAGI-2 schedule requires steps >= 1, got {steps}.")
    linear = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    return apply_flow_shift(linear, shift)


def sample_noise(shape: tuple[int, ...], *, seed: int, stream: str, device: torch.device | str = "cpu") -> torch.Tensor:
    """Deterministic host-drawn fp32 Gaussian noise matching vLLM-Omni MAGI-2."""
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    generator = torch.Generator("cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
    noise = torch.randn(shape, generator=generator, dtype=torch.float32)
    return noise.to(device=device)


@dataclass(frozen=True)
class Magi2EulerSchedule:
    """Coupled dual-modality video/audio Euler clocks."""

    video_ts: torch.Tensor
    audio_ts: torch.Tensor
    video_delta: torch.Tensor
    audio_delta: torch.Tensor

    @classmethod
    def create(
        cls,
        steps: int,
        video_shift: float = 7.0,
        audio_shift: float = 3.0,
        device: torch.device | str = "cpu",
    ) -> Magi2EulerSchedule:
        video = shifted_schedule(steps, video_shift)
        audio = shifted_schedule(steps, audio_shift)
        return cls(
            video_ts=video,
            audio_ts=audio,
            video_delta=(video[:-1] - video[1:]).to(device),
            audio_delta=(audio[:-1] - audio[1:]).to(device),
        )


def sample_score_timesteps(
    batch_size: int,
    *,
    mode: str = "teacher_grid",
    teacher_steps: int = 16,
    video_shift: float = 7.0,
    audio_shift: float = 3.0,
    sigma_min: float = 0.02,
    sigma_max: float = 0.98,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample paired ``(t_video, t_audio)`` score-matching timesteps in fp32.

    - ``"teacher_grid"`` samples an integer index ``j in {1..teacher_steps - 1}`` and
      evaluates the teacher's exact dual-shifted grid (avoiding low-sigma out-of-support
      queries below ``t_video=7/22, t_audio=1/6`` on the 16-step distilled teacher).
    - ``"shifted_continuous"`` draws shared ``u ~ Uniform(sigma_min, sigma_max)`` and
      maps it through ``video_shift`` and ``audio_shift``.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if mode == "teacher_grid":
        if teacher_steps < 2:
            raise ValueError(f"teacher_steps must be >= 2 for teacher_grid, got {teacher_steps}.")
        grid_v = shifted_schedule(teacher_steps, video_shift)
        grid_a = shifted_schedule(teacher_steps, audio_shift)
        idx = torch.randint(1, teacher_steps, (batch_size,), generator=generator)
        return grid_v[idx].to(device=device), grid_a[idx].to(device=device)
    if mode == "shifted_continuous":
        if not 0.0 < sigma_min < sigma_max < 1.0:
            raise ValueError(f"Expected 0 < sigma_min < sigma_max < 1, got [{sigma_min}, {sigma_max}].")
        u = sigma_min + (sigma_max - sigma_min) * torch.rand((batch_size,), generator=generator, dtype=torch.float32)
        return apply_flow_shift(u, video_shift).to(device=device), apply_flow_shift(u, audio_shift).to(device=device)
    raise ValueError(f"Unsupported score_timestep_mode {mode!r}; expected 'teacher_grid' or 'shifted_continuous'.")


class Magi2Scheduler:
    """Lightweight scheduler config holder returned by ``build_scheduler`` for MAGI-2."""

    def __init__(
        self,
        *,
        num_inference_steps: int = 4,
        teacher_num_inference_steps: int = 16,
        video_shift: float = 7.0,
        audio_shift: float = 3.0,
    ) -> None:
        self.num_inference_steps = num_inference_steps
        self.teacher_num_inference_steps = teacher_num_inference_steps
        self.video_shift = video_shift
        self.audio_shift = audio_shift
        self.schedule: Magi2EulerSchedule | None = None
        self.config = type(
            "_Magi2SchedulerConfig",
            (),
            {
                "num_train_timesteps": 1000,
                "video_shift": video_shift,
                "audio_shift": audio_shift,
                "teacher_num_inference_steps": teacher_num_inference_steps,
            },
        )()

    def create_schedule(self, steps: int | None = None, device: torch.device | str = "cpu") -> Magi2EulerSchedule:
        return Magi2EulerSchedule.create(
            steps=self.num_inference_steps if steps is None else steps,
            video_shift=self.video_shift,
            audio_shift=self.audio_shift,
            device=device,
        )
