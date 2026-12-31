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
"""Duplex degeneracy trip-wires and the reward bands every consumer shares.

Rule-reward degeneracy — silence collapse, repetitive speech — is the
documented failure mode of duplex RL, so the thresholds are defined once
here and applied per episode by the turn-taking reward scorer (its
``duplex_episode_failed`` column); the trainer aggregates the scorer's
numeric columns per step. The module also owns the reward bands and the two
timing definitions every consumer shares — the interruption yield latency
and the per-episode rule telemetry — so the scorer, the telemetry and the
evaluation metrics cannot drift apart. The episode-window contract (the
deadlines and the pacing-corruption predicate) lives in
:mod:`verl_omni.utils.duplex.trajectory`; audio geometry comes from the
adapter's layout, never from a cadence constant here.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from verl_omni.utils.duplex.trajectory import (
    AXIS_INTERRUPTION,
    AXIS_PAUSE,
    AXIS_TURN,
    DuplexEpisodeEvent,
    DuplexTrajectory,
    interval_overlap_s,
    trajectory_audio_intervals,
)

__all__ = [
    "TRIP_WIRE_DEFAULTS",
    "TURN_BARGE_IN_SPAN_S",
    "TURN_EARLY_BAND_S",
    "TURN_FULL_CREDIT_BAND_S",
    "DuplexTripWires",
    "YIELD_FULL_CREDIT_BAND_S",
    "duplicate_ngram_share",
    "episode_rule_metrics",
    "interruption_yield_latency",
    "layout_audio_intervals",
    "pause_speaking_fraction",
    "turn_take_latency",
]

#: Latency within this band earns full credit (seconds); beyond the deadline
#: the penalty saturates at -1 past the deadline.
TURN_FULL_CREDIT_BAND_S = 1.0
#: Speech earlier than this after the turn end is graded as an early floor-take,
#: so nothing pulls the policy onto the user's last frame.
TURN_EARLY_BAND_S = 0.3
#: A barge-in deeper than this before the turn end takes the full -1.
TURN_BARGE_IN_SPAN_S = 1.0
#: The yield latency anchors to the interrupting speech *onset*. At the unit
#: decision cadence the first unit after the anchor decides up to one unit
#: later, so a shorter band would be unreachable.
YIELD_FULL_CREDIT_BAND_S = 1.0


@dataclass(frozen=True, slots=True)
class DuplexTripWires:
    """Pre-registered degeneracy thresholds."""

    #: Maximum share of repeated 3-grams in the content-token stream.
    duplicate_ngram_share_max: float = 0.4
    #: Acceptable band for the share of units spent silent.
    silence_share_band: tuple[float, float] = (0.2, 0.9)
    #: Acceptable band for the share of units spent speaking.
    speak_ratio_band: tuple[float, float] = (0.05, 0.8)

    def to_dict(self) -> dict[str, float | tuple[float, float]]:
        return {
            "duplicate_ngram_share_max": self.duplicate_ngram_share_max,
            "silence_share_band": self.silence_share_band,
            "speak_ratio_band": self.speak_ratio_band,
        }


#: The recipe's default trip-wires.
TRIP_WIRE_DEFAULTS = DuplexTripWires()


def episode_rule_metrics(
    trajectory: DuplexTrajectory,
    *,
    silence_token_ids: frozenset[int],
    unit_samples: int,
    audio_tokens_for_samples: Callable[[int], int],
    audio_embeddings_per_second: float,
    ngram: int = 3,
) -> dict[str, float]:
    """One episode's rule-telemetry: ratios, overlap, and repetition.

    Args:
        trajectory: The assembled episode.
        silence_token_ids: The tokens whose decision keeps a unit silent (the
            layout's ``silence_token_ids()``); an empty set falls back to
            scope membership, as :meth:`DuplexTrajectory.unit_decisions` does.
        unit_samples: PCM samples in one engine unit.
        audio_tokens_for_samples: The model's audio-embedding count for a clip
            of the given PCM sample count.
        audio_embeddings_per_second: The model's audio embeddings per second.
        ngram: N-gram width for the duplicate-share metric.

    Returns:
        Flat metrics: ``num_units``, ``speak_ratio``, ``silence_share``,
        ``duplicate_ngram_share``, and the per-axis latency family the rewards
        share (``pause_violations``, ``turn_latency_s``, ``yield_latency_s``;
        ``nan`` when the episode's axis does not measure one, ``inf`` for a
        saturated latency). ``turn_latency_s`` is signed: negative for a
        barge-in before the turn end.
    """
    decisions = trajectory.unit_decisions(silence_token_ids=silence_token_ids)
    num_units = len(decisions)
    if num_units == 0:
        raise ValueError(f"episode {trajectory.session_id} has no unit decisions to measure")
    speaking = sum(1 for decision in decisions if decision.speaking)
    content_stream: list[int] = []
    for decision in decisions:
        if not decision.speaking:
            continue
        tokens = list(decision.action_token_ids)
        if len(tokens) >= 3:
            content_stream.extend(tokens[1:-1])
        elif len(tokens) == 2:
            content_stream.append(tokens[1])
        else:
            content_stream.append(decision.action_token_id)
    duplicate_share = duplicate_ngram_share(content_stream, ngram=ngram)
    metrics: dict[str, float] = {
        "num_units": float(num_units),
        "speak_ratio": speaking / num_units,
        "silence_share": (num_units - speaking) / num_units,
        "duplicate_ngram_share": duplicate_share,
    }
    metrics.update(
        _axis_latencies(
            trajectory,
            decisions,
            unit_samples=unit_samples,
            audio_tokens_for_samples=audio_tokens_for_samples,
            audio_embeddings_per_second=audio_embeddings_per_second,
        )
    )
    return metrics


def _axis_latencies(
    trajectory: DuplexTrajectory,
    decisions: Sequence[Any],
    *,
    unit_samples: int,
    audio_tokens_for_samples: Callable[[int], int],
    audio_embeddings_per_second: float,
) -> dict[str, float]:
    """Pause/turn/yield measurements on the audio clock, not the emission clock."""
    event = trajectory.event
    intervals = trajectory_audio_intervals(
        trajectory,
        unit_samples=unit_samples,
        audio_tokens_for_samples=audio_tokens_for_samples,
        audio_embeddings_per_second=audio_embeddings_per_second,
    )
    paired = list(zip(decisions, intervals, strict=True))
    speaking_times = [start for decision, (start, _end) in paired if decision.speaking]
    silent_times = [start for decision, (start, _end) in paired if not decision.speaking]
    first_speak = speaking_times[0] if speaking_times else None
    metrics: dict[str, float] = {
        "pause_violations": float("nan"),
        "turn_latency_s": float("nan"),
        "yield_latency_s": float("nan"),
    }
    if event.axis == AXIS_PAUSE and event.pause_window_s is not None:
        metrics["pause_violations"] = float(
            sum(
                1
                for decision, interval in zip(decisions, intervals, strict=True)
                if decision.speaking and interval_overlap_s(interval, event.pause_window_s) > 0.0
            )
        )
    elif event.axis == AXIS_TURN and event.user_turn_end_s is not None:
        metrics["turn_latency_s"] = turn_take_latency(first_speak, event.user_turn_end_s)
    elif event.axis == AXIS_INTERRUPTION:
        latency = interruption_yield_latency(event, speaking_times=speaking_times, silent_times=silent_times)
        metrics["yield_latency_s"] = float("inf") if latency is None else latency
    return metrics


def turn_take_latency(first_speak_s: float | None, turn_end_s: float) -> float:
    """Signed delay from the user's turn end to the first speak decision.

    Negative when the policy speaks before the turn ends. ``inf`` when it
    never speaks.
    """
    if first_speak_s is None:
        return float("inf")
    return first_speak_s - turn_end_s


def layout_audio_intervals(layouts: Sequence[Mapping[str, Any]]) -> list[tuple[float, float]]:
    """Audio ``[start, end)`` of each unit layout, as the replay recorded it.

    Args:
        layouts: The replay's ``unit_layouts`` mappings. Every one must carry
            ``audio_start_s`` and ``audio_end_s``: the replay always writes
            them, and a reader that guessed a duration from the emission clock
            would score a different episode than the policy ran.

    Returns:
        One interval per layout, in order.

    Raises:
        ValueError: When a layout lacks its interval, or carries one that is
            not finite, negative, or empty. Gaps between units are fine; an
            unmeasurable interval is not — a NaN end would otherwise slip
            past the ordering check and score the episode as NaN.
    """
    intervals: list[tuple[float, float]] = []
    for layout in layouts:
        if "audio_start_s" not in layout or "audio_end_s" not in layout:
            raise ValueError(
                "duplex unit layouts must carry an explicit audio interval (audio_start_s, audio_end_s); "
                f"got keys {sorted(layout)}"
            )
        start, end = float(layout["audio_start_s"]), float(layout["audio_end_s"])
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise ValueError(
                f"duplex unit audio interval [{start}, {end}) must have finite, non-negative endpoints with start < end"
            )
        intervals.append((start, end))
    return intervals


def pause_speaking_fraction(event: DuplexEpisodeEvent, *, speaking_intervals: Sequence[tuple[float, float]]) -> float:
    """Share of the pause window the policy talked through, in ``[0, 1]``.

    Each speaking unit contributes the overlap of its audio interval with the
    window, so a window that opens inside a unit still counts that unit.

    Args:
        event: The pause episode's annotation.
        speaking_intervals: Audio-clock ``[start, end)`` of the speaking units.

    Raises:
        ValueError: When the pause window has no length.
    """
    window = event.pause_window_s
    length = window[1] - window[0]
    if length <= 0:
        raise ValueError(f"pause window {window} must have positive length")
    return min(1.0, sum(interval_overlap_s(interval, window) for interval in speaking_intervals) / length)


def interruption_yield_latency(
    event: DuplexEpisodeEvent,
    *,
    speaking_times: Sequence[float],
    silent_times: Sequence[float],
) -> float | None:
    """The yield latency from the interrupting speech onset, or ``None``.

    The policy was interrupted when its first speak is at or before the onset,
    including the onset unit the driver uses as the injection point — and a
    policy that had already returned to silence before the onset qualifies
    too: it was on the floor when the interruption began and yields at the
    onset, and the first silent decision at or after the onset measures how
    promptly. A policy that never spoke, or whose first speak falls strictly
    after the onset, had not taken the floor when the interruption began, so
    there is no yield to measure: ``None``. Otherwise the latency runs from
    the onset to the first silent decision at or after it; ``inf`` when the
    policy talks on through the rest of the episode.

    Args:
        event: The interruption episode's annotation (anchors on the unit
            clock — the live re-anchored one, not the corpus-relative mining
            value).
        speaking_times: ``time_s`` of the speaking units, in unit order.
        silent_times: ``time_s`` of the non-speaking units, in unit order.

    Returns:
        The latency in seconds, ``inf`` for no yield, or ``None`` when the
        silence floor failed.
    """
    onset = event.interrupt_speech_onset_s
    if not speaking_times or speaking_times[0] > onset:
        return None
    yield_at = next((time_s for time_s in silent_times if time_s >= onset), None)
    return float("inf") if yield_at is None else yield_at - onset


def duplicate_ngram_share(token_ids: Sequence[int], *, ngram: int = 3) -> float:
    """Share of n-grams that repeat an earlier one (0 for short streams)."""
    if len(token_ids) < ngram:
        return 0.0
    grams = [tuple(token_ids[index : index + ngram]) for index in range(len(token_ids) - ngram + 1)]
    counts = Counter(grams)
    repeated = sum(count for count in counts.values() if count > 1)
    return repeated / len(grams)
