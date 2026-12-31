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
"""Model-agnostic duplex training contract and stack.

``records`` imports the engine's action-record vocabulary and validates sealed
sets; ``trajectory`` assembles an episode's scopes into the trainer's view and
owns the episode-window contract; ``replay_payload`` is the wire form of one
episode's replay. On top of those: ``replay`` collates the engine's unit-window
sequence behind a model's :class:`DuplexReplayLayout`, ``telemetry`` holds the
reward bands and degeneracy trip-wires, ``mining`` turns a two-track corpus into
episode specs, and ``episode_dataset`` cuts those into fed PCM chunks.
"""

from verl_omni.utils.duplex.episode_dataset import DuplexEpisodeDataset, build_episode_chunks, interruption_feed_spans
from verl_omni.utils.duplex.mining import (
    DuplexEpisodeSpec,
    WordTimestamp,
    episode_spec,
    mine_episodes,
    mine_interruption_candidates,
    mine_pause_candidates,
    mine_turn_candidates,
)
from verl_omni.utils.duplex.records import (
    ACTION_CAPTURE_RECORD_VERSION,
    ACTION_FORCED,
    ACTION_KINDS,
    ACTION_REEMIT,
    ACTION_SAMPLED,
    INPUT_ORIGINS,
    ORIGIN_CLIENT,
    ORIGIN_ENGINE,
    RECORD_STATUSES,
    STATUS_COMPLETED,
    STATUS_IN_PROGRESS,
    STATUS_TRUNCATED_CANCEL,
    STATUS_TRUNCATED_CLOSE,
    STATUS_TRUNCATED_INTERRUPTION,
    DuplexAction,
    DuplexActionInputChunk,
    DuplexActionRecord,
    DuplexActionRecordSet,
    DuplexActionStream,
    PartialCaptureError,
    RecordSetError,
    validate_record_sets,
)
from verl_omni.utils.duplex.replay import ContextLayout, DuplexReplayLayout, build_replay
from verl_omni.utils.duplex.replay_payload import (
    DUPLEX_REPLAY_KEY,
    DuplexRefAudio,
    DuplexReplay,
    DuplexUnitLayout,
    replay_payloads_from_batch,
)
from verl_omni.utils.duplex.telemetry import (
    TRIP_WIRE_DEFAULTS,
    TURN_BARGE_IN_SPAN_S,
    TURN_EARLY_BAND_S,
    TURN_FULL_CREDIT_BAND_S,
    YIELD_FULL_CREDIT_BAND_S,
    DuplexTripWires,
    duplicate_ngram_share,
    episode_rule_metrics,
    interruption_yield_latency,
    layout_audio_intervals,
    pause_speaking_fraction,
    turn_take_latency,
)
from verl_omni.utils.duplex.trajectory import (
    AXIS_INTERRUPTION,
    AXIS_PAUSE,
    AXIS_TURN,
    TURN_DEADLINE_S,
    YIELD_DEADLINE_S,
    DuplexEpisodeEvent,
    DuplexTrajectory,
    DuplexUnitDecision,
    interval_overlap_s,
    pacing_corrupted,
    pause_window_overlaps_unit,
    reanchor_interruption,
    trajectory_audio_intervals,
)

__all__ = [
    "ACTION_CAPTURE_RECORD_VERSION",
    "ACTION_FORCED",
    "ACTION_KINDS",
    "ACTION_REEMIT",
    "ACTION_SAMPLED",
    "AXIS_INTERRUPTION",
    "AXIS_PAUSE",
    "AXIS_TURN",
    "DUPLEX_REPLAY_KEY",
    "INPUT_ORIGINS",
    "ORIGIN_CLIENT",
    "ORIGIN_ENGINE",
    "RECORD_STATUSES",
    "STATUS_COMPLETED",
    "STATUS_IN_PROGRESS",
    "STATUS_TRUNCATED_CANCEL",
    "STATUS_TRUNCATED_CLOSE",
    "STATUS_TRUNCATED_INTERRUPTION",
    "TRIP_WIRE_DEFAULTS",
    "TURN_BARGE_IN_SPAN_S",
    "TURN_DEADLINE_S",
    "TURN_EARLY_BAND_S",
    "TURN_FULL_CREDIT_BAND_S",
    "YIELD_DEADLINE_S",
    "YIELD_FULL_CREDIT_BAND_S",
    "ContextLayout",
    "DuplexAction",
    "DuplexActionInputChunk",
    "DuplexActionRecord",
    "DuplexActionRecordSet",
    "DuplexActionStream",
    "DuplexEpisodeEvent",
    "DuplexEpisodeDataset",
    "DuplexEpisodeSpec",
    "DuplexRefAudio",
    "DuplexReplay",
    "DuplexReplayLayout",
    "DuplexTrajectory",
    "DuplexTripWires",
    "DuplexUnitDecision",
    "DuplexUnitLayout",
    "PartialCaptureError",
    "RecordSetError",
    "WordTimestamp",
    "build_episode_chunks",
    "build_replay",
    "duplicate_ngram_share",
    "episode_rule_metrics",
    "episode_spec",
    "interruption_feed_spans",
    "interruption_yield_latency",
    "interval_overlap_s",
    "layout_audio_intervals",
    "mine_episodes",
    "mine_interruption_candidates",
    "mine_pause_candidates",
    "mine_turn_candidates",
    "pacing_corrupted",
    "pause_speaking_fraction",
    "pause_window_overlaps_unit",
    "reanchor_interruption",
    "replay_payloads_from_batch",
    "trajectory_audio_intervals",
    "turn_take_latency",
    "validate_record_sets",
]
