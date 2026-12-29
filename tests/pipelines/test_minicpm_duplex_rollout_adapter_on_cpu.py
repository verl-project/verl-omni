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
"""CPU tests for the MiniCPM-o 4.5 duplex rollout adapter."""

import pytest

from tests.pipelines._minicpm_duplex_fixtures import REF_SAMPLES, FakeStreamingProcessor, layout, trajectory
from verl_omni.pipelines.minicpm.duplex_layout import MiniCPMODuplexLayout
from verl_omni.pipelines.minicpm.duplex_rollout_adapter import (
    DUPLEX_MAX_SESSIONS_ENV,
    MINICPMO_4_5_DUPLEX_PIPELINE,
    MiniCPMODuplexRolloutAdapter,
)
from verl_omni.pipelines.model_base import OmniRolloutPipelineBase
from verl_omni.utils.duplex.records import RecordSetError
from verl_omni.utils.duplex.replay_payload import DUPLEX_REPLAY_KEY, DuplexReplay


def test_adapter_registers_under_its_own_pipeline_name():
    adapter = OmniRolloutPipelineBase.get_class("minicpmo_4_5_duplex")
    assert adapter is MiniCPMODuplexRolloutAdapter
    # The parent's thinker-only registration stays intact (subclass registration).
    assert OmniRolloutPipelineBase.get_class("minicpmo_4_5") is not MiniCPMODuplexRolloutAdapter


def test_stage_configs_keep_the_native_duplex_runtime():
    stages = MiniCPMODuplexRolloutAdapter.build_stage_configs("duplex")
    (stage,) = stages
    assert stage.stage_id == 0
    assert getattr(stage, "supports_duplex_mrv2", False)
    assert getattr(stage, "supports_native_mrv2_data_plane", False)
    assert MINICPMO_4_5_DUPLEX_PIPELINE.duplex_plugin  # the engine's duplex plugin rides along
    assert MINICPMO_4_5_DUPLEX_PIPELINE.model_type == "minicpmo_4_5_duplex"
    assert MiniCPMODuplexRolloutAdapter.get_pipeline_id("duplex") == "minicpmo_4_5_duplex"


def test_only_the_duplex_mode_is_accepted():
    with pytest.raises(ValueError, match="duplex only"):
        MiniCPMODuplexRolloutAdapter.build_stage_configs("thinker_only")
    with pytest.raises(ValueError, match="duplex only"):
        MiniCPMODuplexRolloutAdapter.deploy_config_overrides("thinker_talker")
    with pytest.raises(ValueError, match="no stage 1"):
        MiniCPMODuplexRolloutAdapter.get_stage_engine_extras(1, "duplex")


def test_inherited_mode_dispatch_resolves_for_duplex():
    # The strategy reads these on every deploy-config write; the parent's mode
    # check accepts thinker modes only, so the duplex override routes them here.
    assert MiniCPMODuplexRolloutAdapter.policy_stage_id(pipeline_mode="duplex") == 0
    assert MiniCPMODuplexRolloutAdapter.weight_sync_stage_ids(pipeline_mode="duplex") is None
    assert MiniCPMODuplexRolloutAdapter.rollout_flags(pipeline_mode="duplex") == {}
    assert MiniCPMODuplexRolloutAdapter.validate_async_chunk("duplex", None) is True
    assert MiniCPMODuplexRolloutAdapter.validate_async_chunk("duplex", False) is False


def test_adapter_declares_the_loop_s_framing_contract():
    adapter = MiniCPMODuplexRolloutAdapter
    assert adapter.duplex_rollout_supported is True
    assert adapter.duplex_sample_rate_hz == MiniCPMODuplexLayout.sample_rate_hz == 16000
    assert adapter.duplex_unit_samples == MiniCPMODuplexLayout.unit_samples == 16000
    assert adapter.duplex_audio_embeddings_per_second == MiniCPMODuplexLayout.audio_embeddings_per_second == 10.0
    assert adapter.duplex_audio_tokens_for_samples(16000) == 10
    assert adapter.duplex_audio_tokens_for_samples(REF_SAMPLES) == 60


def test_session_config_carries_the_speech_gated_listen_opt_in():
    # The driver merges extra_body key-wise over its own auto_response; the
    # plugin key that keeps a sampled listen during user speech must survive.
    assert MiniCPMODuplexRolloutAdapter.duplex_session_config("/models/MiniCPM-o-4_5") == {
        "extra_body": {"allow_speech_interruption": True},
        "instructions": "",
    }


@pytest.mark.parametrize("instructions", [None, "", "You are terse."])
def test_session_config_passes_the_instructions_to_the_session(instructions):
    # Rollout/replay parity: the plugin builds the system prompt from the session
    # instructions exactly as the replay's context layout does, so the loop's
    # parity guard (a row's instructions must reach the session config) holds.
    policy = pytest.importorskip(
        "vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy",
        reason="the engine's MiniCPM-o 4.5 duplex policy module is not importable",
    )
    config = MiniCPMODuplexRolloutAdapter.duplex_session_config(None, instructions=instructions)
    replay_text = layout().context_layout(instructions, ref_audio_rows=60).instructions
    assert policy.MiniCPMO45DuplexPolicy.session_context_texts(config["instructions"], True) == (
        policy.MiniCPMO45DuplexPolicy.session_context_texts(replay_text, True)
    )


def test_deploy_config_declares_duplex_session_mode(monkeypatch):
    monkeypatch.delenv(DUPLEX_MAX_SESSIONS_ENV, raising=False)
    assert MiniCPMODuplexRolloutAdapter.deploy_config_overrides("duplex") == {
        "session_mode": "duplex",
        "model_runner": "v2",
        "duplex_session": {
            "max_sessions": 16,
            "max_pending_output_events_per_session": 8192,
            "max_pending_output_bytes_per_session": 32 * 1024 * 1024,
        },
    }
    monkeypatch.setenv(DUPLEX_MAX_SESSIONS_ENV, "4")
    session = MiniCPMODuplexRolloutAdapter.deploy_config_overrides("duplex")["duplex_session"]
    assert session["max_sessions"] == 4
    assert session["max_pending_output_events_per_session"] == 8192
    monkeypatch.setenv(DUPLEX_MAX_SESSIONS_ENV, "nope")
    with pytest.raises(ValueError, match=DUPLEX_MAX_SESSIONS_ENV):
        MiniCPMODuplexRolloutAdapter.deploy_config_overrides("duplex")
    monkeypatch.setenv(DUPLEX_MAX_SESSIONS_ENV, "0")
    with pytest.raises(ValueError, match=DUPLEX_MAX_SESSIONS_ENV):
        MiniCPMODuplexRolloutAdapter.deploy_config_overrides("duplex")


def test_thinker_only_stage_extras_stay_clean():
    # The duplex stage must not inherit the thinker-only LLM-arch/async overrides:
    # the duplex runtime owns the model class.
    assert MiniCPMODuplexRolloutAdapter.get_stage_engine_extras(0, "duplex") == {}
    assert MiniCPMODuplexRolloutAdapter.get_stage_engine_extras(0, "duplex", model_config=object()) == {}
    assert MiniCPMODuplexRolloutAdapter.get_engine_hf_overrides("duplex") == {}


class _Tokenizer:
    pass


def _fake_output(payload):
    from verl.experimental.agent_loop.agent_loop import AgentLoopOutput

    return AgentLoopOutput(
        prompt_ids=[0],
        response_ids=[],
        response_mask=[],
        num_turns=2,
        metrics={},
        extra_fields={"duplex_replay_payload": payload},
    )


def test_postprocess_maps_the_replay_onto_the_policy_sequence():
    from verl_omni.utils.duplex.replay import build_replay

    replay = build_replay(trajectory(), layout())
    output = MiniCPMODuplexRolloutAdapter.postprocess_agent_loop_output(
        _fake_output(replay), tokenizer=_Tokenizer(), response_length=256
    )
    assert output.prompt_ids == replay.prompt_ids
    assert output.response_ids == replay.response_ids
    assert output.response_mask == replay.response_mask
    # Engine-captured logprobs stay in the replay payload; the output column
    # stays unset so verl's rollout-correction never mixes them with the
    # trainer-recomputed old_log_probs.
    assert output.response_logprobs is None
    payload = output.extra_fields[DUPLEX_REPLAY_KEY]
    assert payload["response_logprobs"] == replay.response_logprobs
    assert "unit_pcm" not in payload  # the actor micro-batch drops the raw PCM
    restored = DuplexReplay.from_extra_fields(payload)
    assert restored.response_ids == replay.response_ids
    assert restored.instructions == replay.instructions
    assert "duplex_replay_payload" not in output.extra_fields


def _empty_replay() -> DuplexReplay:
    """The loop's degenerate payload: no units, no context."""
    return DuplexReplay(
        session_id="failed-episode",
        seed=1,
        prompt_ids=[],
        response_ids=[],
        response_mask=[],
        pg_mask=[],
        audio_bounds=[],
        unit_layouts=[],
        unit_pcm=[],
        response_logprobs=[],
        event={"axis": "turn"},
        status="failed",
        model_extension={},
        sampling_params=(),
        instructions="",
        sample_rate_hz=16000,
        unit_samples=16000,
    )


def test_postprocess_places_one_masked_token_for_an_empty_replay():
    empty = _empty_replay()
    output = MiniCPMODuplexRolloutAdapter.postprocess_agent_loop_output(
        _fake_output(empty), tokenizer=_Tokenizer(), response_length=8
    )
    assert output.prompt_ids == [0] and output.response_ids == [0] and output.response_mask == [0]
    assert output.extra_fields["advantage_mask"] == [0]


def test_postprocess_rejects_missing_and_malformed_payloads():
    from verl.experimental.agent_loop.agent_loop import AgentLoopOutput

    empty = AgentLoopOutput(prompt_ids=[0], response_ids=[], response_mask=[], num_turns=2, metrics={}, extra_fields={})
    with pytest.raises(RuntimeError, match="did not return a replay payload"):
        MiniCPMODuplexRolloutAdapter.postprocess_agent_loop_output(empty, tokenizer=_Tokenizer(), response_length=8)
    malformed = AgentLoopOutput(
        prompt_ids=[0],
        response_ids=[],
        response_mask=[],
        num_turns=2,
        metrics={},
        extra_fields={"duplex_replay_payload": {"prompt_ids": []}},
    )
    with pytest.raises(TypeError, match="DuplexReplay"):
        MiniCPMODuplexRolloutAdapter.postprocess_agent_loop_output(malformed, tokenizer=_Tokenizer(), response_length=8)


def test_build_duplex_replay_attaches_streaming_mels():
    replay = MiniCPMODuplexRolloutAdapter.build_duplex_replay(
        trajectory(), processor=FakeStreamingProcessor(), instructions="", model_path=None, pg_tokens="control"
    )
    assert replay.unit_mels is not None and len(replay.unit_mels) == len(replay.unit_layouts)
    # Mel frames per unit window: the 1035 ms pre-roll ingestion then 1000 ms chunks.
    assert replay.unit_mel_lens == [104, 101, 101, 101]
    assert all(
        MiniCPMODuplexLayout.audio_tokens_for_mel_frames(mel_frames) == layout_.num_audio_tokens
        for mel_frames, layout_ in zip(replay.unit_mel_lens, replay.unit_layouts, strict=True)
    )
    assert replay.ref_audio is None  # no model path: a reference-less build
    payload = replay.to_extra_fields(include_pcm=False)
    assert payload["unit_mels"] == replay.unit_mels


def test_build_duplex_replay_resolves_the_bundled_ref_audio_from_the_model_path(tmp_path):
    # The engine embeds <model snapshot>/assets/HT_ref_audio.wav in every
    # duplex session; threading the actor checkpoint path through
    # build_duplex_replay must reproduce the 70-id context (8 prefix + 60
    # reference rows + 2 suffix) with the reference block as the first span.
    import numpy as np
    import soundfile as sf

    samples = REF_SAMPLES  # the bundled asset: 6.016 s at 16 kHz
    assert MiniCPMODuplexLayout.audio_tokens_for_samples(samples) == 60
    snapshot = tmp_path / "snapshot"
    (snapshot / "assets").mkdir(parents=True)
    sf.write(str(snapshot / "assets" / "HT_ref_audio.wav"), np.zeros(samples, dtype=np.float32), 16000)
    replay = MiniCPMODuplexRolloutAdapter.build_duplex_replay(
        trajectory(), processor=FakeStreamingProcessor(), instructions="", model_path=str(snapshot)
    )
    assert len(replay.prompt_ids) == 70
    assert replay.ref_audio is not None and replay.ref_audio.num_audio_tokens == 60
    assert replay.audio_bounds[0] == [8, 68]
    assert replay.unit_mels is not None and len(replay.unit_mels) == 5  # reference clip + four units
    assert replay.unit_mel_lens[0] == 602  # the offline-tower frames of the bundled clip


def test_build_duplex_replay_fails_closed_on_a_checkpoint_without_the_reference_clip(tmp_path):
    bare = tmp_path / "bare"
    bare.mkdir()
    with pytest.raises(RecordSetError, match="bundles no assets/HT_ref_audio.wav"):
        MiniCPMODuplexRolloutAdapter.build_duplex_replay(
            trajectory(), processor=FakeStreamingProcessor(), instructions="", model_path=str(bare)
        )
