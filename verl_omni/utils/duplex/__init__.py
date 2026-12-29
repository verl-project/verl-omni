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
"""Model-agnostic duplex training contract: action records, trajectory, replay payload.

``records`` imports the engine's action-record vocabulary and validates sealed
sets; ``trajectory`` assembles an episode's scopes into the trainer's view and
owns the episode-window contract; ``replay_payload`` is the wire form of one
episode's replay. Later training-stack modules (replay collation, telemetry,
mining) build on these three.
"""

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
from verl_omni.utils.duplex.replay_payload import (
    DUPLEX_REPLAY_KEY,
    DuplexRefAudio,
    DuplexReplay,
    DuplexUnitLayout,
    replay_payloads_from_batch,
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
    "TURN_DEADLINE_S",
    "YIELD_DEADLINE_S",
    "DuplexAction",
    "DuplexActionInputChunk",
    "DuplexActionRecord",
    "DuplexActionRecordSet",
    "DuplexActionStream",
    "DuplexEpisodeEvent",
    "DuplexRefAudio",
    "DuplexReplay",
    "DuplexTrajectory",
    "DuplexUnitDecision",
    "DuplexUnitLayout",
    "PartialCaptureError",
    "RecordSetError",
    "interval_overlap_s",
    "pacing_corrupted",
    "pause_window_overlaps_unit",
    "reanchor_interruption",
    "replay_payloads_from_batch",
    "trajectory_audio_intervals",
    "validate_record_sets",
]
