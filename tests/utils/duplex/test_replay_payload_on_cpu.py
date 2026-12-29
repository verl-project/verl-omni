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
"""CPU tests for the duplex replay payload: its wire round trip and the micro-batch lookup."""

import numpy as np
import pytest
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorData, NonTensorStack

from tests.utils.duplex._duplex_fixtures import LISTEN_TOKEN_ID
from verl_omni.utils.duplex.replay_payload import (
    DUPLEX_REPLAY_KEY,
    DuplexRefAudio,
    DuplexReplay,
    DuplexUnitLayout,
    replay_payloads_from_batch,
)

_INSTRUCTIONS = "Fixture system text."


def _layout(**overrides) -> DuplexUnitLayout:
    fields = dict(
        unit_index=0,
        origin="client",
        audio_span=(2, 4),
        action_position=4,
        num_audio_tokens=2,
        speaking=False,
        time_s=0.0,
        audio_start_s=0.5,
        audio_end_s=1.5,
        action_positions=(4,),
        action_token_ids=(LISTEN_TOKEN_ID,),
    )
    fields.update(overrides)
    return DuplexUnitLayout(**fields)


def _replay(**overrides) -> DuplexReplay:
    fields = dict(
        session_id="duplex-abc",
        seed=7,
        prompt_ids=[1, 2],
        response_ids=[3, LISTEN_TOKEN_ID],
        response_mask=[0, 1],
        pg_mask=[0, 1],
        audio_bounds=[[1, 3]],
        unit_layouts=[_layout()],
        unit_pcm=[np.arange(8, dtype=np.float32)],
        response_logprobs=[0.0, -0.2],
        event={"axis": "turn", "user_turn_end_s": 2.0},
        status="completed",
        model_extension={"fixture_model": {}},
        sampling_params=({"temperature": 0.7},),
        instructions=_INSTRUCTIONS,
        sample_rate_hz=16000,
        unit_samples=16000,
    )
    fields.update(overrides)
    return DuplexReplay(**fields)


def test_extra_fields_round_trip_preserves_every_field():
    replay = _replay(
        ref_audio=DuplexRefAudio(
            pcm=np.ones(4, dtype=np.float32), sample_rate=16000, num_audio_tokens=2, source="test"
        ),
        unit_mels=[np.ones((2, 3), dtype=np.float32)],
        unit_mel_lens=[2],
    )
    payload = replay.to_extra_fields()
    assert payload["instructions"] == _INSTRUCTIONS
    assert payload["sample_rate_hz"] == 16000 and payload["unit_samples"] == 16000
    restored = DuplexReplay.from_extra_fields(payload)
    assert restored.instructions == _INSTRUCTIONS
    assert restored.sample_rate_hz == 16000 and restored.unit_samples == 16000
    assert restored.unit_layouts == replay.unit_layouts
    assert restored.unit_layouts[0].audio_start_s == 0.5 and restored.unit_layouts[0].audio_end_s == 1.5
    assert restored.prompt_ids == replay.prompt_ids
    assert restored.response_ids == replay.response_ids
    assert restored.response_mask == replay.response_mask
    assert restored.pg_mask == replay.pg_mask
    assert restored.audio_bounds == replay.audio_bounds
    assert restored.response_logprobs == replay.response_logprobs
    assert restored.event == replay.event
    assert restored.status == "completed"
    assert restored.model_extension == replay.model_extension
    assert restored.sampling_params == replay.sampling_params
    assert np.array_equal(restored.unit_pcm[0], replay.unit_pcm[0])
    assert restored.unit_mel_lens == [2]
    assert restored.ref_audio is not None
    np.testing.assert_array_equal(restored.ref_audio.pcm, replay.ref_audio.pcm)
    assert restored.ref_audio.source == "test"
    assert restored.ref_audio.sample_rate == 16000 and restored.ref_audio.num_audio_tokens == 2


def test_extra_fields_without_pcm_round_trip_drops_the_audio_samples():
    payload = _replay(
        ref_audio=DuplexRefAudio(pcm=np.ones(4, dtype=np.float32), sample_rate=16000, num_audio_tokens=2, source="test")
    ).to_extra_fields(include_pcm=False)
    assert "unit_pcm" not in payload and "pcm" not in payload["ref_audio"]
    restored = DuplexReplay.from_extra_fields(payload)
    assert restored.unit_pcm == []
    assert restored.ref_audio is not None and restored.ref_audio.pcm is None
    assert restored.ref_audio.source == "test"
    assert restored.unit_mels is None and restored.unit_mel_lens is None


@pytest.mark.parametrize("key", ["instructions", "sample_rate_hz", "unit_samples"])
def test_from_extra_fields_requires_the_payload_s_contract_keys(key):
    payload = _replay().to_extra_fields()
    del payload[key]
    with pytest.raises(ValueError, match=f"missing required key {key!r}"):
        DuplexReplay.from_extra_fields(payload)


@pytest.mark.parametrize("key", ["audio_start_s", "audio_end_s"])
def test_from_extra_fields_requires_each_unit_s_audio_interval(key):
    # No reader-side cadence: the interval is the adapter's to write.
    payload = _replay().to_extra_fields()
    del payload["unit_layouts"][0][key]
    with pytest.raises(ValueError, match=f"duplex unit layout is missing required key {key!r}"):
        DuplexReplay.from_extra_fields(payload)


@pytest.mark.parametrize("value", [None, 7, ["text"]])
def test_from_extra_fields_refuses_a_non_text_instructions(value):
    # A null would otherwise read back as the string "None": no reader-side default.
    payload = _replay().to_extra_fields()
    payload["instructions"] = value
    with pytest.raises(ValueError, match="key 'instructions' must be a string"):
        DuplexReplay.from_extra_fields(payload)


@pytest.mark.parametrize("value", [[], "bad", 3])
def test_from_extra_fields_refuses_a_malformed_reference_clip(value):
    # Silent discard would train on a context that never carried the reference block.
    payload = _replay().to_extra_fields()
    payload["ref_audio"] = value
    with pytest.raises(ValueError, match="ref_audio must be a mapping or null"):
        DuplexReplay.from_extra_fields(payload)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        pytest.param("response_mask", [1], "has 1 entries for 2 response tokens", id="mask-short"),
        pytest.param("pg_mask", [0, 1, 0], "has 3 entries for 2 response tokens", id="gate-long"),
        pytest.param("response_logprobs", [0.0], "has 1 entries for 2 response tokens", id="logprobs-short"),
        pytest.param("response_mask", [0, 2], "must be binary", id="mask-non-binary"),
        pytest.param("pg_mask", [1, 1], "subset of response_mask", id="gate-outside-mask"),
    ],
)
def test_from_extra_fields_refuses_misaligned_or_non_binary_masks(field, value, message):
    payload = _replay().to_extra_fields()
    payload[field] = value
    with pytest.raises(ValueError, match=message):
        DuplexReplay.from_extra_fields(payload)


def test_extra_fields_round_trip_keeps_empty_mel_lens_and_an_unstamped_time():
    replay = _replay(unit_layouts=[_layout(time_s=None)], unit_mels=[], unit_mel_lens=[])
    restored = DuplexReplay.from_extra_fields(replay.to_extra_fields())
    assert restored.unit_mel_lens == [] and restored.unit_mels == []
    assert restored.unit_layouts[0].time_s is None


def test_replay_payload_key_is_namespaced():
    assert DUPLEX_REPLAY_KEY == "duplex_replay"


def _payload() -> dict:
    return _replay().to_extra_fields()


@pytest.mark.parametrize("micro_batch", [None, {}, {"input_ids": [1]}, {"extra_fields": [{}]}, {"extra_fields": [[]]}])
def test_batch_without_a_replay_column_is_not_duplex(micro_batch):
    assert replay_payloads_from_batch(micro_batch) is None


def test_batch_carries_the_replay_column_in_every_verl_shape():
    payload = _payload()
    batches = [
        {DUPLEX_REPLAY_KEY: [payload]},
        {"extra_fields": [{DUPLEX_REPLAY_KEY: payload}]},
        {"non_tensor_batch": {"extra_fields": [{DUPLEX_REPLAY_KEY: payload}]}},
        {DUPLEX_REPLAY_KEY: (payload,), "extra_fields": "ignored"},
    ]
    stack = TensorDict({}, batch_size=[1])
    stack["extra_fields"] = NonTensorStack.from_list([NonTensorData({DUPLEX_REPLAY_KEY: payload})])
    batches.append(stack)
    for micro_batch in batches:
        entries = replay_payloads_from_batch(micro_batch)
        assert entries == [payload]
        assert isinstance(entries[0], dict)  # the raw mapping, never a DuplexReplay


def test_batch_keeps_row_order_and_duplicated_rows():
    first, second = _payload(), _payload()
    second["seed"] = 8
    assert replay_payloads_from_batch({DUPLEX_REPLAY_KEY: [second, first, second]}) == [second, first, second]
    stacked = TensorDict({}, batch_size=[3])
    stacked[DUPLEX_REPLAY_KEY] = NonTensorStack.from_list(
        [NonTensorData(first), NonTensorData(second), NonTensorData(first)]
    )
    assert replay_payloads_from_batch(stacked) == [first, second, first]


@pytest.mark.parametrize("extra", [[{}, {DUPLEX_REPLAY_KEY: _payload()}], [{DUPLEX_REPLAY_KEY: _payload()}, {}]])
def test_batch_mixing_duplex_and_non_duplex_rows_fails_closed(extra):
    with pytest.raises(ValueError, match="mixes duplex and non-duplex rows"):
        replay_payloads_from_batch({"extra_fields": extra})


@pytest.mark.parametrize("entry", [None, {}, "payload", 7], ids=["none", "empty", "str", "int"])
def test_batch_with_an_empty_or_non_mapping_entry_fails_closed(entry):
    with pytest.raises(ValueError, match="non-empty replay payload mappings"):
        replay_payloads_from_batch({DUPLEX_REPLAY_KEY: [_payload(), entry]})
    with pytest.raises(ValueError, match="non-empty replay payload mappings"):
        replay_payloads_from_batch({"extra_fields": [{DUPLEX_REPLAY_KEY: entry}]})
