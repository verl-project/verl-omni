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
"""EOS-conditioned SQUIM reward for the MiniCPM-o talker stage.

A decoded talker response is scored by its acoustic quality (the merged
SQUIM objective scorer) when it ended on its own codec stop token, and by
``truncation_penalty`` times that score when the rollout hit its length cap
instead. Offline validation on 288 (complete, truncated) pairs of decoded
thinker-talker rollouts showed why the condition is needed: SQUIM alone
cannot gate completeness — a truncated clip stays acoustically clean (full
0.882 vs 25%-truncated 0.811, with 73/96 truncated clips still above 0.8) —
while the conditioned form separates every (complete, truncated) pair as
soon as ``truncation_penalty`` sits below the worst per-pair complete /
truncated score ratio (0.906); the default 0.5 puts the worst truncated
score below every complete one.

The rollout side is the ``thinker_talker_audio`` pipeline mode: the engine's
frozen Code2Wav stage decodes the codec frames, and the rollout publishes
the waveform (``audio`` / ``audio_sample_rate``) next to the completion
flag (``talker_ended_on_stop``). Both ride the agent loop's reward path into
this scorer's ``extra_info``.
"""

from __future__ import annotations

import math

__all__ = ["compute_score"]

#: Kept below the worst measured complete/truncated SQUIM ratio (0.906) with
#: margin: 0.5 puts the worst truncated score under every complete one.
DEFAULT_TRUNCATION_PENALTY = 0.5


def _ended_on_stop(extra_info: dict | None) -> bool:
    """Read the rollout's completion flag; a missing flag fails closed.

    Args:
        extra_info: The manager-injected metadata carrying the rollout's
            ``talker_ended_on_stop`` field.

    Returns:
        Whether the response emitted its codec stop token.

    Raises:
        KeyError: When the flag is absent — the reward only applies to
            ``thinker_talker_audio`` rollouts that publish it.
    """
    ended = (extra_info or {}).get("talker_ended_on_stop")
    if not isinstance(ended, bool):
        raise KeyError(
            "talker SQUIM rewards require extra_info['talker_ended_on_stop'] from the "
            "rollout; run with rollout pipeline_mode=thinker_talker_audio."
        )
    return ended


def _decoded_waveform(extra_info: dict | None) -> tuple:
    """Read the rollout's decoded waveform and sample rate.

    Args:
        extra_info: The manager-injected metadata carrying the rollout's
            ``audio`` waveform and ``audio_sample_rate``.

    Returns:
        ``(waveform, sample_rate)`` for the decoded response.

    Raises:
        KeyError: When either field is absent — the reward only applies to
            ``thinker_talker_audio`` rollouts that publish them.
    """
    info = extra_info or {}
    audio, sample_rate = info.get("audio"), info.get("audio_sample_rate")
    if audio is None or sample_rate is None:
        raise KeyError(
            "talker SQUIM rewards require extra_info['audio'] and "
            "extra_info['audio_sample_rate'] from the rollout; run with rollout "
            "pipeline_mode=thinker_talker_audio."
        )
    return audio, sample_rate


def compute_score(
    data_source: str,
    solution_str: str | None,
    ground_truth: str | None = None,
    extra_info: dict | None = None,
    *,
    truncation_penalty: float = DEFAULT_TRUNCATION_PENALTY,
    **kwargs,
) -> dict:
    """Score one decoded talker response: SQUIM, conditioned on completion.

    Args:
        data_source: The dataset source (unused, part of the scorer contract).
        solution_str: The decoded response — whitespace-separated codec ids
            (unused; the completion signal is the rollout's stop flag).
        ground_truth: Unused, part of the scorer contract.
        extra_info: The rollout's decoded waveform, sample rate and
            completion flag (see the module docstring).
        truncation_penalty: Multiplier applied to the SQUIM score of a
            response that never emitted its stop token. Below the worst
            measured complete/truncated ratio it guarantees every truncated
            score sits under every complete one.
        **kwargs: Absorbs forwarded config keys the scorer does not use.

    Returns:
        ``{"score": float}`` — the conditioned SQUIM score in [0, 1] — plus
        the raw SQUIM predictions as ``squim_stoi`` / ``squim_pesq`` /
        ``squim_sisdr`` and ``talker_ended_on_stop`` (1.0 / 0.0), which the
        reward manager surfaces as extra metrics.
    """
    from verl_omni.utils.reward_score.scorers.squim import compute_score as squim_score

    if not math.isfinite(float(truncation_penalty)) or not 0.0 <= float(truncation_penalty) <= 1.0:
        raise ValueError(f"truncation_penalty must be a finite value in [0, 1], got {truncation_penalty!r}.")
    ended = _ended_on_stop(extra_info)
    result = dict(squim_score(_decoded_waveform(extra_info)))
    if not ended:
        result["score"] = result["score"] * float(truncation_penalty)
    result["talker_ended_on_stop"] = float(ended)
    return result
