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
"""Full-Duplex-Bench v1 rule-metric harness over dumped duplex replays.

Restricted to FDB-v1's rule-based timing metrics — pause-violation rate, turn
latency distribution, and barge-in yield latency (from the interrupting
speech onset) — computed over dumped duplex replays rather than a live
interactive judge. Consumes the JSONL dump the agent loop writes with
``VERL_OMNI_DUPLEX_REPLAY_DUMP_DIR`` set (one
``DuplexReplay.to_extra_fields()`` payload per line), so evaluation runs
after the fact, offline, on any checkpoint's rollout.

Usage::

    python tools/duplex/fdb_metrics.py <dump.jsonl>...
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from statistics import median
from typing import Any

from verl_omni.utils.duplex.telemetry import interruption_yield_latency, layout_audio_intervals
from verl_omni.utils.duplex.trajectory import (
    AXIS_INTERRUPTION,
    AXIS_PAUSE,
    AXIS_TURN,
    DuplexEpisodeEvent,
    interval_overlap_s,
)

__all__ = ["fdb_rule_metrics", "main"]


def _episode_measurements(payload: Mapping[str, Any]) -> dict[str, float] | None:
    """Episode-relative timing measurements from one replay dump line, or ``None`` off the three axes."""
    event_payload = payload.get("event") or {}
    axis = event_payload.get("axis")
    layouts = payload.get("unit_layouts") or []
    if axis not in (AXIS_PAUSE, AXIS_TURN, AXIS_INTERRUPTION) or not layouts:
        return None
    event = DuplexEpisodeEvent.from_mapping(event_payload)
    intervals = layout_audio_intervals(layouts)
    speaking_intervals = [interval for interval, layout in zip(intervals, layouts, strict=True) if layout["speaking"]]
    speaking_times = [start for start, _end in speaking_intervals]
    silent_times = [start for (start, _end), layout in zip(intervals, layouts, strict=True) if not layout["speaking"]]
    measurements: dict[str, float] = {"num_units": float(len(layouts))}
    if axis == AXIS_PAUSE:
        window = event.pause_window_s
        # Interval overlap, like the pause reward: a unit that starts before
        # the window but talks into it still violates it.
        measurements["pause_violation"] = float(
            any(interval_overlap_s(interval, window) > 0.0 for interval in speaking_intervals)
        )
    elif axis == AXIS_TURN:
        turn_end = event.user_turn_end_s
        onset = next((time_s for time_s in speaking_times if time_s >= turn_end), None)
        measurements["took_turn"] = float(onset is not None)
        measurements["turn_latency_s"] = onset - turn_end if onset is not None else float("inf")
    else:
        latency = interruption_yield_latency(event, speaking_times=speaking_times, silent_times=silent_times)
        # The silence floor (None) saturates like talking on through the episode.
        measurements["yield_latency_s"] = float("inf") if latency is None else latency
    return measurements


def fdb_rule_metrics(payloads: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Aggregate FDB-v1 rule metrics over dumped replays.

    Args:
        payloads: The replay dump entries (one per episode).

    Returns:
        ``pause_violation_rate``, ``turn_taking_rate``, ``turn_latency_s``
        (median over episodes that took the turn), ``yield_rate``, and
        ``yield_latency_s`` (median over episodes that yielded), plus counts,
        all under the ``fdb/`` prefix; a rate over no episodes is omitted.
    """
    pause_hits: list[float] = []
    turn_latencies: list[float] = []
    turn_taken: list[float] = []
    yield_latencies: list[float] = []
    yielded: list[float] = []
    counts = {"pause": 0, "turn": 0, "interruption": 0}
    for payload in payloads:
        measurements = _episode_measurements(payload)
        if measurements is None:
            continue
        if "pause_violation" in measurements:
            counts["pause"] += 1
            pause_hits.append(measurements["pause_violation"])
        if "took_turn" in measurements:
            counts["turn"] += 1
            turn_taken.append(measurements["took_turn"])
            if measurements["took_turn"] > 0:
                turn_latencies.append(measurements["turn_latency_s"])
        if "yield_latency_s" in measurements:
            counts["interruption"] += 1
            if measurements["yield_latency_s"] != float("inf"):
                yielded.append(1.0)
                yield_latencies.append(measurements["yield_latency_s"])
            else:
                yielded.append(0.0)  # talked on through the episode, or never spoke before the onset
    metrics: dict[str, float] = {
        "fdb/pause_episodes": float(counts["pause"]),
        "fdb/turn_episodes": float(counts["turn"]),
        "fdb/interruption_episodes": float(counts["interruption"]),
    }
    if pause_hits:
        metrics["fdb/pause_violation_rate"] = sum(pause_hits) / len(pause_hits)
    if turn_taken:
        metrics["fdb/turn_taking_rate"] = sum(turn_taken) / len(turn_taken)
    if turn_latencies:
        metrics["fdb/turn_latency_s_median"] = median(turn_latencies)
    if yielded:
        metrics["fdb/yield_rate"] = sum(yielded) / len(yielded)
    if yield_latencies:
        metrics["fdb/yield_latency_s_median"] = median(yield_latencies)
    return metrics


def _read_dump(path: Path) -> Iterable[Mapping[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: ``python tools/duplex/fdb_metrics.py <dump.jsonl>...``; prints one metric block per dump."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        print(__doc__)
        return 2
    for argument in arguments:
        metrics = fdb_rule_metrics(_read_dump(Path(argument)))
        print(json.dumps({"dump": argument, **metrics}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
