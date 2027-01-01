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
"""CPU tests for ``tools/duplex/fdb_metrics.py``: the Full-Duplex-Bench v1 rule metrics over a replay dump."""

from __future__ import annotations

import json

import pytest

from tests.tools.duplex._gate_fixtures import load_gate
from tests.utils.duplex._duplex_fixtures import interruption_event
from verl_omni.utils.duplex.trajectory import AXIS_INTERRUPTION, AXIS_PAUSE, AXIS_TURN


@pytest.fixture
def fdb(monkeypatch):
    return load_gate(monkeypatch, "fdb_metrics")


def _replay_payload(axis: str, speaking: list[bool], times: list[float] | None = None) -> dict:
    """One dump line: ``speaking`` decisions over one-second units starting at ``times``."""
    times = times or [float(index) for index in range(len(speaking))]
    event = {
        AXIS_PAUSE: {"axis": axis, "pause_window_s": [1.0, 3.0]},
        AXIS_TURN: {"axis": axis, "user_turn_end_s": 2.0},
        AXIS_INTERRUPTION: interruption_event(onset_s=2.0, end_s=5.0),
    }[axis]
    return {
        "event": event,
        "unit_layouts": [
            {"time_s": time_s, "audio_start_s": time_s, "audio_end_s": time_s + 1.0, "speaking": speaks}
            for time_s, speaks in zip(times, speaking, strict=True)
        ],
    }


def test_fdb_rule_metrics_over_dumped_replays(fdb):
    payloads = [
        _replay_payload(AXIS_PAUSE, [False, True, False]),  # violation
        _replay_payload(AXIS_PAUSE, [False, False, False]),  # clean
        _replay_payload(AXIS_TURN, [False, False, True, True], times=[0.0, 1.0, 3.0, 4.0]),  # 1 s latency
        _replay_payload(AXIS_TURN, [False, False, False]),  # never took the floor
        _replay_payload(AXIS_INTERRUPTION, [True, True, False], times=[0.0, 1.0, 3.0]),  # 1 s after the onset
        _replay_payload(AXIS_INTERRUPTION, [True, True, True]),  # never yielded
        _replay_payload(AXIS_INTERRUPTION, [False, False, False, False]),  # never spoke: the silence floor
        {"event": {"axis": "pause"}, "unit_layouts": []},  # a degenerate dump line scores nothing
    ]
    metrics = fdb.fdb_rule_metrics(payloads)
    assert metrics["fdb/pause_violation_rate"] == pytest.approx(0.5)
    assert metrics["fdb/turn_taking_rate"] == pytest.approx(0.5)
    assert metrics["fdb/turn_latency_s_median"] == pytest.approx(1.0)
    assert metrics["fdb/yield_rate"] == pytest.approx(1 / 3)
    assert metrics["fdb/yield_latency_s_median"] == pytest.approx(1.0)
    assert (metrics["fdb/pause_episodes"], metrics["fdb/turn_episodes"], metrics["fdb/interruption_episodes"]) == (
        2.0,
        2.0,
        3.0,
    )
    # A dump with no episodes of an axis omits that axis's rates instead of dividing by zero.
    empty = fdb.fdb_rule_metrics([])
    assert empty == {"fdb/pause_episodes": 0.0, "fdb/turn_episodes": 0.0, "fdb/interruption_episodes": 0.0}


def test_main_prints_one_metric_block_per_dump(fdb, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dump = tmp_path / "duplex_replay.jsonl"
    lines = [json.dumps(_replay_payload(AXIS_PAUSE, [False, True])), ""]  # the second unit talks through the window
    dump.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    assert fdb.main([dump.name]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["dump"] == dump.name
    assert printed["fdb/pause_violation_rate"] == 1.0
    assert fdb.main([]) == 2  # no dumps: usage, not a silent success


def test_pause_violation_counts_an_overlap_started_before_the_window(fdb):
    """A unit that starts before the pause window but talks into it violates it —

    overlap, not the unit's start time (as ``pause_speaking_fraction`` measures).
    """
    talking_through = {
        "event": {"axis": "pause", "pause_window_s": [0.5, 0.9]},
        "unit_layouts": [{"time_s": 0.0, "audio_start_s": 0.0, "audio_end_s": 1.0, "speaking": True}],
    }
    assert fdb.fdb_rule_metrics([talking_through])["fdb/pause_violation_rate"] == 1.0
    # A unit that ends before the window opens does not violate it.
    ends_early = {
        "event": {"axis": "pause", "pause_window_s": [0.5, 0.9]},
        "unit_layouts": [{"time_s": 0.0, "audio_start_s": 0.0, "audio_end_s": 0.4, "speaking": True}],
    }
    assert fdb.fdb_rule_metrics([ends_early])["fdb/pause_violation_rate"] == 0.0


def test_medians_take_the_even_count_middle(fdb):
    """Two latencies report their mean, not the upper middle; the omission of a

    summary with no contributing episode stays.
    """
    turns = [
        _replay_payload(AXIS_TURN, [False, False, True, True], times=[0.0, 1.0, 3.0, 4.0]),  # latency 1 s
        _replay_payload(AXIS_TURN, [False, False, True, True], times=[0.0, 1.0, 5.0, 6.0]),  # latency 3 s
    ]
    yields = [
        _replay_payload(AXIS_INTERRUPTION, [True, True, False], times=[0.0, 1.0, 3.0]),  # yields 1 s after onset
        _replay_payload(AXIS_INTERRUPTION, [True, True, False], times=[0.0, 1.0, 4.5]),  # 2.5 s after onset
    ]
    metrics = fdb.fdb_rule_metrics(turns + yields)
    assert metrics["fdb/turn_latency_s_median"] == pytest.approx(2.0)
    assert metrics["fdb/yield_latency_s_median"] == pytest.approx(1.75)
