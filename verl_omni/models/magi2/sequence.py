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

"""Geometry and flow times for native MAGI-2 text-to-audio-video replay."""

import math
from dataclasses import dataclass

import torch

VIDEO_CHANNELS = 48
AUDIO_CHANNELS = 64
TEXT_CHANNELS = 5120
DENOISING_STEPS = 16
VIDEO_SHIFT = 7.0
AUDIO_SHIFT = 3.0
_FPS = 25.0


def flow_times(step_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Map shared ODE step IDs to the separate native FP32 video and audio times."""
    u = step_ids.float() / DENOISING_STEPS

    def shifted(amount: float) -> torch.Tensor:
        return amount * u / (1 + (amount - 1) * u)

    return shifted(VIDEO_SHIFT), shifted(AUDIO_SHIFT)


@dataclass(frozen=True)
class Magi2Geometry:
    """The fixed actor bucket, derived from request frames before native padding."""

    t: int
    h: int
    w: int
    audio_rows: int

    @classmethod
    def from_request(cls, frames: int, height: int, width: int, fps: float) -> "Magi2Geometry":
        """Compute video and audio latent sizes for a 25 fps request."""
        if fps != _FPS or frames < 2 or min(height, width) < 16 or height % 16 or width % 16:
            raise ValueError("MAGI-2 training requires a 25 fps bucket with at least 2 frames and a 16-aligned size")
        t = max(1, math.ceil((frames - 2) / 4) + 1)
        output_frames = 4 * (t - 1) + 2
        audio = math.ceil(output_frames * 44_100 / (_FPS * 1024))
        return cls(t, height // 16, width // 16, audio)

    @property
    def video_rows(self) -> int:
        """Number of video tokens in time, height and width order."""
        return self.t * self.h * self.w

    def coordinates(self, text_rows: int, device: torch.device) -> torch.Tensor:
        """Construct the text axis, grid coordinates and reference sizes in sequence order."""
        video_seconds = (1 + (self.t - 1) * 4) / _FPS
        span = max(video_seconds, self.audio_rows / 43.066)
        video_time = torch.zeros(self.t, dtype=torch.float32, device=device)
        if self.t > 1:
            index = torch.arange(self.t - 1, dtype=torch.float32, device=device)
            video_time[1:] = (1 / _FPS + (span - 1 / _FPS) / (self.t - 1) * (index + 0.5)) * 5

        audio_time = (
            (torch.arange(self.audio_rows, dtype=torch.float32, device=device) + 0.5) * (span / self.audio_rows) * 5
        )
        vh = torch.arange(self.h, dtype=torch.float32, device=device)
        vw = torch.arange(self.w, dtype=torch.float32, device=device)
        video = torch.stack(torch.meshgrid(video_time, vh, vw, indexing="ij"), dim=-1).reshape(-1, 3)
        audio = torch.stack((audio_time, torch.zeros_like(audio_time), torch.zeros_like(audio_time)), dim=-1)
        text = torch.zeros(text_rows, 3, dtype=torch.float32, device=device)

        def group(positions: torch.Tensor, axis: torch.Tensor, grid: tuple[int, int, int], ref: tuple[int, int, int]):
            shape = torch.tensor(grid + ref, dtype=torch.float32, device=device).expand(positions.shape[0], -1)
            return torch.cat((axis.view(-1, 1), positions, shape), dim=-1)

        video_grid = (self.t, self.h, self.w)
        audio_grid = (self.audio_rows, 1, 1)
        return torch.cat(
            (
                group(video, video.new_zeros(video.size(0)), video_grid, video_grid),
                group(audio, audio.new_ones(audio.size(0)), audio_grid, audio_grid),
                group(
                    text,
                    torch.arange(2, 2 + text_rows, device=device, dtype=torch.float32),
                    (text_rows, 1, 1),
                    (1, 1, 1),
                ),
            ),
            dim=0,
        )


def flow_time_features(times: torch.Tensor) -> torch.Tensor:
    """Build the native 64 channels of cosine then sine features per token."""
    frequencies = torch.exp(-math.log(10000) * torch.arange(32, dtype=torch.float32, device=times.device) / 32)
    phase = (times.float() * 1000).unsqueeze(-1) * frequencies
    return torch.cat((phase.cos(), phase.sin()), dim=-1)
