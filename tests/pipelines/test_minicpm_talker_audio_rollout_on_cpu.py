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
"""CPU tests for the thinker_talker_audio rollout mode and its reward fields."""

import importlib.util
import unittest
from types import SimpleNamespace

import pytest
import torch

_STACK_MISSING = importlib.util.find_spec("verl") is None or importlib.util.find_spec("vllm_omni") is None


def _load_stack_module(name: str):
    """Import a verl_omni module, skipping the test when the stack is absent."""
    if _STACK_MISSING:
        raise unittest.SkipTest("requires the verl_omni dependency stack")
    return importlib.import_module(name)


adapter_module = _load_stack_module("verl_omni.pipelines.minicpm.omni_rollout_adapter")
MiniCPMORolloutAdapter = adapter_module.MiniCPMORolloutAdapter
MINICPM_TALKER_REPLAY_KEY = _load_stack_module(
    "verl_omni.pipelines.minicpm.talker_training_adapter"
).MINICPM_TALKER_REPLAY_KEY
_agent_loop = _load_stack_module("verl.experimental.agent_loop.agent_loop")
AgentLoopMetrics, AgentLoopOutput = _agent_loop.AgentLoopMetrics, _agent_loop.AgentLoopOutput

TTS_BOS, TTS_EOS, CODEC_EOS = 700, 701, 6561


class _Tokenizer:
    """Token-id stub mapping the talker markers the span math reads."""

    def convert_tokens_to_ids(self, token):
        return {"<|tts_bos|>": TTS_BOS, "<|tts_eos|>": TTS_EOS}.get(token, None)


def _stage_output(stage_id: int, token_ids: list[int], multimodal_output: dict | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        stage_id=stage_id,
        outputs=[SimpleNamespace(token_ids=list(token_ids))],
        multimodal_output=multimodal_output or {},
    )


def _decoder_output(**multimodal) -> SimpleNamespace:
    output = SimpleNamespace(stage_id=2, outputs=[])
    output.multimodal_output = multimodal
    return output


def _agent_output(codec_ids: list[int], text_response_ids: list[int]) -> AgentLoopOutput:
    return AgentLoopOutput(
        prompt_ids=[1, TTS_BOS, 2, TTS_EOS],
        response_ids=list(codec_ids),
        response_mask=[1] * len(codec_ids),
        metrics=AgentLoopMetrics(),
        extra_fields={
            "tts_audio_codes": torch.tensor(codec_ids, dtype=torch.long),
            "tts_text_response_ids": list(text_response_ids),
        },
    )


def test_audio_mode_keeps_the_engines_three_stage_topology():
    stages = MiniCPMORolloutAdapter.build_stage_configs("thinker_talker_audio")

    assert len(stages) == 3
    assert MiniCPMORolloutAdapter.get_pipeline_id("thinker_talker_audio") == "minicpmo_4_5_talker_audio"


def test_audio_mode_flags_weight_sync_and_policy_stage():
    flags = MiniCPMORolloutAdapter.rollout_flags("thinker_talker_audio")

    # Only the thinker is demoted at runtime; the talker keeps its engine
    # role (non-final, bridging to Code2Wav) and the decoder stays final.
    assert flags == {0: {"return_hidden_states": True, "final_output": False, "final_output_type": None}}
    assert MiniCPMORolloutAdapter.weight_sync_stage_ids("thinker_talker_audio") == [1]
    assert MiniCPMORolloutAdapter.policy_stage_id("thinker_talker_audio") == 1
    assert MiniCPMORolloutAdapter.get_stage_engine_extras(0, "thinker_talker_audio") == {"async_scheduling": False}
    assert MiniCPMORolloutAdapter.get_stage_engine_extras(2, "thinker_talker_audio") == {}


def test_audio_mode_still_requires_serial_execution():
    assert MiniCPMORolloutAdapter.validate_async_chunk("thinker_talker_audio", None) is False
    with pytest.raises(ValueError, match="async_chunk=false"):
        MiniCPMORolloutAdapter.validate_async_chunk("thinker_talker_audio", True)


def test_combine_publishes_the_decoded_waveform_next_to_the_codec_frames():
    thinker = _stage_output(0, [TTS_BOS, 9, 9, TTS_EOS])
    talker = _stage_output(1, [10, 11, CODEC_EOS])
    decoder = _decoder_output(audio=torch.linspace(-0.5, 0.5, 2400), sr=torch.tensor(24_000))

    selected, fields = MiniCPMORolloutAdapter.combine_engine_outputs([thinker, talker, decoder], {})

    assert selected is talker
    assert fields["tts_audio_codes"].tolist() == [10, 11, CODEC_EOS]
    assert fields["tts_text_response_ids"] == [TTS_BOS, 9, 9, TTS_EOS]
    assert fields["audio_sample_rate"] == 24_000
    assert fields["audio"].shape == (2400,)


def test_combine_without_a_decoder_output_stays_on_the_codec_contract():
    thinker = _stage_output(0, [TTS_BOS, 9, TTS_EOS])
    talker = _stage_output(1, [10, CODEC_EOS])

    _, fields = MiniCPMORolloutAdapter.combine_engine_outputs([thinker, talker], {})

    assert "audio" not in fields and "audio_sample_rate" not in fields


@pytest.mark.parametrize(
    "multimodal",
    [
        {"audio": torch.ones(2, 2400), "sr": torch.tensor(24_000)},  # not mono
        {"audio": torch.ones(0), "sr": torch.tensor(24_000)},  # empty
        {"audio": torch.ones(2400, 1), "sr": torch.tensor(24_000)},  # leading dim not singleton
        {"audio": torch.ones(2400), "sr": torch.tensor([24_000, 16_000])},  # two rates
        {"audio": torch.ones(2400), "sr": torch.tensor(0)},  # non-positive rate
        {"audio": torch.ones(2400), "sr": torch.tensor(24_000.5)},  # non-integer rate
        {"audio": torch.ones(2400)},  # no rate
    ],
)
def test_combine_rejects_a_decoder_output_off_the_audio_contract(multimodal):
    talker = _stage_output(1, [10, CODEC_EOS])
    decoder = _decoder_output(**multimodal)

    with pytest.raises(RuntimeError):
        MiniCPMORolloutAdapter.combine_engine_outputs([talker, decoder], {})


def test_postprocess_publishes_the_completion_flag_and_keeps_the_audio_fields():
    output = _agent_output([10, 11, CODEC_EOS], [TTS_BOS, 9, TTS_EOS])
    output.extra_fields["audio"] = torch.linspace(-0.5, 0.5, 2400)
    output.extra_fields["audio_sample_rate"] = 24_000

    processed = MiniCPMORolloutAdapter.postprocess_agent_loop_output(
        output, tokenizer=_Tokenizer(), response_length=2048
    )

    assert processed.response_ids == [10, 11, CODEC_EOS]
    assert processed.extra_fields["talker_ended_on_stop"] is True
    assert processed.extra_fields["audio_sample_rate"] == 24_000  # rides alongside the flag
    assert MINICPM_TALKER_REPLAY_KEY in processed.extra_fields


def test_postprocess_flags_a_length_capped_response_as_not_ended():
    output = _agent_output([10, 11, 12], [TTS_BOS, 9, TTS_EOS])  # no stop token in the codec frames

    processed = MiniCPMORolloutAdapter.postprocess_agent_loop_output(
        output, tokenizer=_Tokenizer(), response_length=2048
    )

    assert processed.extra_fields["talker_ended_on_stop"] is False


def test_the_audio_pipeline_promotes_the_talker_to_a_final_output():
    engine = adapter_module.MINICPMO_4_5_PIPELINE.stages
    audio = adapter_module.MINICPMO_4_5_TALKER_AUDIO_PIPELINE.stages

    # The thinker and the decoder are the engine's own stage objects; only
    # the talker is promoted — the orchestrator publishes completion outputs
    # for final stages only, so the training rollout needs the talker final.
    assert audio[0] is engine[0]
    assert audio[2] is engine[2]
    assert audio[1].final_output is True
    assert audio[1].final_output_type == "codec"
    assert adapter_module.MINICPMO_4_5_TALKER_AUDIO_PIPELINE.model_type == "minicpmo_4_5_talker_audio"
