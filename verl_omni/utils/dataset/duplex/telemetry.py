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
"""Duplex degeneracy trip-wire definitions (RFC verl-omni #905 §3.5).

Rule-reward degeneracy — silence collapse, repetitive speech — is the
documented failure mode of duplex RL, so the thresholds are defined once
here and applied per episode by the turn-taking reward scorer (its
``duplex_episode_failed`` column); the trainer aggregates the scorer's
numeric columns per step. The module also owns the reward bands and the two
timing definitions every consumer shares — the interruption yield latency
and the pacing-corruption predicate — so the scorer, the telemetry, the FDB
metrics and the agent loop cannot drift apart.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from verl_omni.utils.dataset.duplex.trajectory import (
    AXIS_INTERRUPTION,
    AXIS_PAUSE,
    AXIS_TURN,
    DuplexEpisodeEvent,
    DuplexTrajectory,
)

__all__ = [
    "AUDIO_EMBEDDINGS_PER_SECOND",
    "TRIP_WIRE_DEFAULTS",
    "TURN_BARGE_IN_SPAN_S",
    "TURN_DEADLINE_S",
    "TURN_EARLY_BAND_S",
    "TURN_FULL_CREDIT_BAND_S",
    "UNIT_DURATION_S",
    "DuplexTripWires",
    "YIELD_DEADLINE_S",
    "YIELD_FULL_CREDIT_BAND_S",
    "duplicate_ngram_share",
    "episode_rule_metrics",
    "interruption_yield_latency",
    "interval_overlap_s",
    "layout_audio_intervals",
    "pacing_corrupted",
    "pause_speaking_fraction",
    "pause_window_overlaps_unit",
    "turn_take_latency",
]

#: Latency within this band earns full credit (seconds); beyond the deadline
#: the penalty saturates at -1 past the deadline.
TURN_FULL_CREDIT_BAND_S = 1.0
TURN_DEADLINE_S = 3.0
#: Speech earlier than this after the turn end is graded as an early floor-take,
#: so nothing pulls the policy onto the user's last frame.
TURN_EARLY_BAND_S = 0.3
#: A barge-in deeper than this before the turn end takes the full -1.
TURN_BARGE_IN_SPAN_S = 1.0
#: Audio carried by one exact duplex unit (16 000 samples).
UNIT_DURATION_S = 1.0
#: Tower rows per second of duplex audio. One exact unit pools to ten embeddings.
AUDIO_EMBEDDINGS_PER_SECOND = 10.0
#: The yield latency anchors to the interrupting speech *onset*. At the 1 Hz
#: decision cadence the first unit after the anchor decides a second later,
#: so a shorter band would be unreachable.
YIELD_FULL_CREDIT_BAND_S = 1.0
YIELD_DEADLINE_S = 3.0


@dataclass(frozen=True, slots=True)
class DuplexTripWires:
    """Pre-registered degeneracy thresholds (RFC #905 §3.6)."""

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
    listen_token_id: int,
    ngram: int = 3,
) -> dict[str, float]:
    """One episode's rule-telemetry: ratios, overlap, and repetition.

    Args:
        trajectory: The assembled episode.
        listen_token_id: The ``<|listen|>`` id separating listen from speak.
        ngram: N-gram width for the duplicate-share metric.

    Returns:
        Flat metrics: ``num_units``, ``speak_ratio``, ``silence_share``,
        ``duplicate_ngram_share``, and the per-axis latency family the rewards
        share (``pause_violations``, ``turn_latency_s``, ``yield_latency_s``;
        ``nan`` when the episode's axis does not measure one, ``inf`` for a
        saturated latency). ``turn_latency_s`` is signed: negative for a
        barge-in before the turn end.
    """
    decisions = trajectory.unit_decisions(listen_token_id=listen_token_id)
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
    metrics.update(_axis_latencies(trajectory, decisions))
    return metrics


def _axis_latencies(trajectory: DuplexTrajectory, decisions: Sequence[Any]) -> dict[str, float]:
    """Pause/turn/yield measurements on the audio clock, not the emission clock."""
    # Imported lazily: replay imports this module.
    from verl_omni.utils.dataset.duplex.replay import trajectory_audio_intervals

    event = trajectory.event
    intervals = trajectory_audio_intervals(trajectory)
    if len(intervals) != len(decisions):
        raise ValueError(
            f"episode {trajectory.session_id} has {len(decisions)} decisions and {len(intervals)} audio intervals"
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


def interval_overlap_s(interval: tuple[float, float], window: tuple[float, float]) -> float:
    """Seconds of ``interval`` that lie inside ``window``. Both are ``[start, end)``."""
    return max(0.0, min(interval[1], window[1]) - max(interval[0], window[0]))


def layout_audio_intervals(layouts: Sequence[Mapping[str, Any]]) -> list[tuple[float, float]]:
    """Audio ``[start, end)`` of each unit layout.

    A layout that carries ``audio_start_s`` and ``audio_end_s`` uses that
    interval. A layout without them is one second starting at ``time_s``.
    Mixing the two shapes in one episode is an error.
    """
    if not layouts:
        return []
    explicit = ["audio_start_s" in layout and "audio_end_s" in layout for layout in layouts]
    if any(explicit) and not all(explicit):
        raise ValueError("duplex unit layouts must all carry an audio interval, or none of them")
    if all(explicit):
        intervals: list[tuple[float, float]] = []
        for layout in layouts:
            start, end = float(layout["audio_start_s"]), float(layout["audio_end_s"])
            if end <= start:
                raise ValueError(f"duplex unit audio interval [{start}, {end}) must be non-empty")
            intervals.append((start, end))
        return intervals
    return [(float(layout["time_s"]), float(layout["time_s"]) + UNIT_DURATION_S) for layout in layouts]


def _overlap_s(unit_time_s: float, window: tuple[float, float]) -> float:
    """Seconds of the unit's audio interval ``[t, t + UNIT_DURATION_S)`` inside ``window``."""
    return interval_overlap_s((unit_time_s, unit_time_s + UNIT_DURATION_S), window)


def _speaking_intervals(
    *,
    speaking_times: Sequence[float] | None,
    speaking_intervals: Sequence[tuple[float, float]] | None,
) -> Sequence[tuple[float, float]]:
    if (speaking_times is None) == (speaking_intervals is None):
        raise TypeError("pass exactly one of speaking_times or speaking_intervals")
    if speaking_intervals is not None:
        return speaking_intervals
    return [(time_s, time_s + UNIT_DURATION_S) for time_s in speaking_times or ()]


def pause_speaking_fraction(
    event: DuplexEpisodeEvent,
    *,
    speaking_times: Sequence[float] | None = None,
    speaking_intervals: Sequence[tuple[float, float]] | None = None,
) -> float:
    """Share of the pause window the policy talked through, in ``[0, 1]``.

    Each speaking unit contributes the overlap of its audio interval with the
    window, so a window that opens inside a unit still counts that unit.
    ``speaking_times`` are the starts of one-second units. ``speaking_intervals``
    are explicit ``[start, end)`` audio intervals.
    """
    window = event.pause_window_s
    length = window[1] - window[0]
    if length <= 0:
        raise ValueError(f"pause window {window} must have positive length")
    intervals = _speaking_intervals(speaking_times=speaking_times, speaking_intervals=speaking_intervals)
    return min(1.0, sum(interval_overlap_s(interval, window) for interval in intervals) / length)


def pause_window_overlaps_unit(
    event: DuplexEpisodeEvent,
    *,
    unit_times: Sequence[float] | None = None,
    unit_intervals: Sequence[tuple[float, float]] | None = None,
) -> bool:
    """Whether any unit's audio interval overlaps the pause window.

    A window that falls entirely into a gap between units cannot be graded.
    ``unit_times`` are the starts of one-second units.
    """
    intervals = _speaking_intervals(speaking_times=unit_times, speaking_intervals=unit_intervals)
    return any(interval_overlap_s(interval, event.pause_window_s) > 0.0 for interval in intervals)


def interruption_yield_latency(
    event: DuplexEpisodeEvent,
    *,
    speaking_times: Sequence[float],
    silent_times: Sequence[float],
) -> float | None:
    """The yield latency from the interrupting speech onset, or ``None``.

    The policy was interrupted when its first speak is at or before the onset,
    including the onset unit the driver uses as the injection point. A policy
    that never spoke, or whose first speak falls strictly after the onset,
    was not speaking when the interruption began: ``None``. Otherwise the
    latency runs from the onset to the first silent decision at or after it;
    ``inf`` when the policy talks on through the rest of the episode.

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


def pacing_corrupted(
    event: DuplexEpisodeEvent,
    engine_unit_times: Sequence[float],
    *,
    turn_deadline_s: float = TURN_DEADLINE_S,
    yield_deadline_s: float = YIELD_DEADLINE_S,
) -> bool:
    """Whether an engine-injected silent unit landed inside the scored window.

    The driver submits one chunk per unit on the native 1 s cadence; when it
    misses the deadline the runtime's silence-continuation clock injects a
    unit of its own (``origin=engine``). The times are that unit's audio-clock
    starts — the same clock as the window — not its emission timestamps. The
    agent loop drops the episode (``duplex_pacing_corrupted`` = 1.0; the
    trainer's per-step mean is the drop rate) and the scorer reports the same
    predicate. An engine unit strictly outside the window leaves the episode
    scoreable.

    Args:
        event: The episode's annotation. Interruption anchors are audio-clock
            starts. Pause and turn windows are corpus seconds.
        engine_unit_times: Audio-clock starts of the engine-origin units.
        turn_deadline_s: The turn window's end, offset from
            ``user_turn_end_s``.
        yield_deadline_s: The interruption window's end, offset from the
            interrupting speech onset.

    Returns:
        True when any engine unit's audio start lies in the scored window
        (``[user_turn_end_s, +turn_deadline_s)`` or
        ``[interrupt_speech_onset_s, +yield_deadline_s)``), or, on a pause
        episode, when its 1 s of audio overlaps the pause window.
    """
    if event.axis == AXIS_PAUSE:
        return pause_window_overlaps_unit(event, unit_times=engine_unit_times)
    if event.axis == AXIS_TURN:
        window = (event.user_turn_end_s, event.user_turn_end_s + turn_deadline_s)
    elif event.axis == AXIS_INTERRUPTION:
        window = (event.interrupt_speech_onset_s, event.interrupt_speech_onset_s + yield_deadline_s)
    else:
        raise ValueError(f"unknown duplex event axis {event.axis!r}")
    start, end = window
    return any(start <= time_s < end for time_s in engine_unit_times)


def duplicate_ngram_share(token_ids: Sequence[int], *, ngram: int = 3) -> float:
    """Share of n-grams that repeat an earlier one (0 for short streams)."""
    if len(token_ids) < ngram:
        return 0.0
    grams = [tuple(token_ids[index : index + ngram]) for index in range(len(token_ids) - ngram + 1)]
    counts = Counter(grams)
    repeated = sum(count for count in counts.values() if count > 1)
    return repeated / len(grams)
