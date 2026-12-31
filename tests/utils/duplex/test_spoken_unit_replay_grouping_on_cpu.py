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
"""One unit audio block per ingested unit, whatever its token count."""

import numpy as np
import pytest

from tests.utils.duplex._duplex_fixtures import (
    CHUNK_EOS_TOKEN_ID,
    LISTEN_TOKEN_ID,
    SPEAK_CONTENT_TOKEN_ID,
    TURN_EOS_TOKEN_ID,
    FakeDuplexLayout,
    listen_unit,
    record_set_wire,
    spoken_unit,
)
from verl_omni.utils.duplex.replay import build_replay
from verl_omni.utils.duplex.trajectory import AXIS_TURN, DuplexEpisodeEvent, DuplexTrajectory

#: The token a mid-turn listen draw is rewritten to by the engine's sampler: a forced, non-decision row.
FORCED_CONTENT_TOKEN_ID = 7
_PLACEHOLDERS = 10


def _units() -> list[dict]:
    """Five ingested units: listen, engine silence, a 5-token spoken unit, a turn-end unit, listen."""
    five_token_spoken = spoken_unit(
        token_ids=[SPEAK_CONTENT_TOKEN_ID] * 4,
        emission_ns=3_000_000_000,
    )
    # The third step draws listen mid-turn: the engine emits a forced content token instead —
    # a forced row carrying the raw draw's logprob.
    five_token_spoken["actions"][2] = (FORCED_CONTENT_TOKEN_ID, "forced", -0.7, "content", "mid_turn_listen_rewrite")
    turn_eos_unit = spoken_unit(token_ids=[SPEAK_CONTENT_TOKEN_ID, TURN_EOS_TOKEN_ID], emission_ns=4_000_000_000)
    return [
        listen_unit(emission_ns=1_000_000_000),
        listen_unit(origin="engine", kind="forced", reason="force_listen", emission_ns=2_000_000_000),
        five_token_spoken,
        turn_eos_unit,
        listen_unit(emission_ns=5_000_000_000),
    ]


#: Each unit's non-``reemit`` tokens (what its unit block must hold) and their kinds.
_UNIT_TOKENS = [
    ([LISTEN_TOKEN_ID], ["sampled"]),
    ([LISTEN_TOKEN_ID], ["forced"]),
    (
        [
            SPEAK_CONTENT_TOKEN_ID,
            SPEAK_CONTENT_TOKEN_ID,
            FORCED_CONTENT_TOKEN_ID,
            SPEAK_CONTENT_TOKEN_ID,
            CHUNK_EOS_TOKEN_ID,
        ],
        ["sampled", "sampled", "forced", "sampled", "sampled"],
    ),
    ([SPEAK_CONTENT_TOKEN_ID, TURN_EOS_TOKEN_ID, CHUNK_EOS_TOKEN_ID], ["sampled", "sampled", "sampled"]),
    ([LISTEN_TOKEN_ID], ["sampled"]),
]


def test_spoken_unit_replay_grouping():
    units = _units()
    rng = np.random.default_rng(3)
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=DuplexEpisodeEvent(axis=AXIS_TURN, user_turn_end_s=2.0),
        record_set_wires=[record_set_wire(units=units)],
        client_audio_chunks=(chunks := [rng.standard_normal(16000).astype(np.float32) for _ in range(4)]),
    )
    layout = FakeDuplexLayout()
    replay = build_replay(trajectory, layout)
    num_units = len(units)
    prompt_length = len(replay.prompt_ids)
    response_ids, response_mask = replay.response_ids, replay.response_mask

    # Exactly one unit block per ingested unit: intra-unit content tokens, the
    # boundary and the reemit rows add none.
    assert response_ids.count(layout.unit_token_id) == num_units
    assert response_ids.count(layout.unit_end_token_id) == num_units
    assert len(replay.unit_layouts) == num_units
    assert len(replay.audio_bounds) == num_units
    assert response_ids.count(CHUNK_EOS_TOKEN_ID) == 2  # the two boundaries, each replayed once

    cursor = 0
    for unit_layout, (tokens, kinds) in zip(replay.unit_layouts, _UNIT_TOKENS, strict=True):
        window_length = 1 + _PLACEHOLDERS + len(tokens) + 1
        block = response_ids[cursor : cursor + window_length]
        # The opener, its audio placeholders, the unit's tokens in order, the close.
        assert block == [
            layout.unit_token_id,
            *[layout.audio_placeholder_token_id] * _PLACEHOLDERS,
            *tokens,
            layout.unit_end_token_id,
        ]
        first_token = cursor + 1 + _PLACEHOLDERS
        assert unit_layout.action_position == first_token
        assert unit_layout.action_positions == tuple(range(first_token, first_token + len(tokens)))
        assert unit_layout.action_token_ids == tuple(tokens)
        audio_start = prompt_length + cursor + 1
        assert replay.audio_bounds[unit_layout.unit_index] == [audio_start, audio_start + _PLACEHOLDERS]
        assert unit_layout.audio_span == (audio_start, audio_start + _PLACEHOLDERS)
        # Mask 1 only at sampled action tokens; 0 at forced tokens and framing.
        assert response_mask[cursor : cursor + window_length] == [0] * (1 + _PLACEHOLDERS) + [
            int(kind == "sampled") for kind in kinds
        ] + [0]
        cursor += window_length
    # Across a spoken unit -> reemit -> next unit the restated terminator adds
    # nothing between the close and the next opener: the engine's scheduler drops a
    # segment's final sampled token and re-injects it at the next prefill, so its
    # KV holds the terminator once, and the replayed input holds it once too.
    spoken_end = sum(1 + _PLACEHOLDERS + len(tokens) + 1 for tokens, _ in _UNIT_TOKENS[:3])
    assert response_ids[spoken_end - 2 : spoken_end + 1 + _PLACEHOLDERS] == [
        CHUNK_EOS_TOKEN_ID,
        layout.unit_end_token_id,
        layout.unit_token_id,
        *[layout.audio_placeholder_token_id] * _PLACEHOLDERS,
    ]
    assert cursor == len(response_ids) == len(response_mask) == len(replay.response_logprobs)

    # A forced token inside a spoken unit is masked while its sampled siblings are not.
    spoken = replay.unit_layouts[2]
    forced_position = spoken.action_positions[2]
    assert response_ids[forced_position] == FORCED_CONTENT_TOKEN_ID and response_mask[forced_position] == 0
    assert [response_mask[position] for position in spoken.action_positions] == [1, 1, 0, 1, 1]
    # Captured logprobs ride the sampled tokens only.
    assert replay.response_logprobs[spoken.action_positions[0]] == pytest.approx(-1.3)
    assert replay.response_logprobs[spoken.action_positions[1]] == pytest.approx(-1.2)
    assert replay.response_logprobs[forced_position] == 0.0
    assert sum(response_mask) == 9

    # One PCM stream position per unit; the engine unit is one unit of digital silence;
    # the replayed client PCM is the fed audio itself, in feed order.
    assert [pcm.size for pcm in replay.unit_pcm] == [layout.unit_samples] * num_units
    client_pcm = [
        pcm
        for pcm, unit_layout in zip(replay.unit_pcm, replay.unit_layouts, strict=True)
        if unit_layout.origin == "client"
    ]
    np.testing.assert_array_equal(np.stack(client_pcm), np.stack(chunks))
    assert np.all(replay.unit_pcm[1] == 0.0) and replay.unit_layouts[1].origin == "engine"
    assert all(np.any(replay.unit_pcm[index] != 0.0) for index in (0, 2, 3, 4))
