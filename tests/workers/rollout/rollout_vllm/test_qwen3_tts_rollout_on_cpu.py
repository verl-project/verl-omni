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
"""CPU contracts for Qwen3-TTS's multi-stage rollout integration."""

import subprocess
import sys
from itertools import accumulate
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorStack

pytest.importorskip("verl")
pytest.importorskip("vllm_omni")

from vllm import SamplingParams

from verl_omni.agent_loop.single_turn_agent_loop import OmniSingleTurnAgentLoop
from verl_omni.pipelines.model_base import OmniRolloutPipelineBase
from verl_omni.pipelines.qwen3_tts import omni_rollout_adapter
from verl_omni.pipelines.qwen3_tts.omni_rollout_adapter import (
    Qwen3TTSRolloutAdapter,
    prepare_code2wav_input_for_policy_replay,
)
from verl_omni.pipelines.qwen3_tts.rollout_utils import QWEN3_TTS_REPLAY_KEY
from verl_omni.pipelines.qwen3_tts.talker_training_adapter import Qwen3TTSTalkerAdapter
from verl_omni.pipelines.rollout_request import OmniRolloutRequest
from verl_omni.workers.rollout.vllm_rollout.vllm_omni_ar_strategy import ARStrategy
from verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server import vLLMOmniHttpServer


class _Tokenizer:
    def decode(self, token_ids, **kwargs):
        return "first text" if token_ids == [1] else "other text"

    def __call__(self, text, **kwargs):
        return {"input_ids": list(range(len(text)))}


def test_external_module_import_registers_omni_agent_loop():
    code = """
import vllm.utils.import_utils as import_utils

NoGPU = type("NoGPU", (), {
    "nvmlInit": staticmethod(lambda: None),
    "nvmlDeviceGetCount": staticmethod(lambda: 0),
    "nvmlShutdown": staticmethod(lambda: None),
    "NVML_GPU_FABRIC_UUID_LEN": 16,
})
import_utils.import_pynvml = lambda: NoGPU

import vllm_omni.platforms as platforms
from vllm_omni.platforms.interface import UnspecifiedOmniPlatform

platforms._current_omni_platform = UnspecifiedOmniPlatform()

import verl_omni
from verl.experimental.agent_loop.agent_loop import _agent_loop_registry

target = _agent_loop_registry[\"omni_single_turn_agent\"][\"_target_\"]
assert target == \"verl_omni.agent_loop.single_turn_agent_loop.OmniSingleTurnAgentLoop\"
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_optional_rollout_hooks_preserve_existing_ar_defaults():
    first, final = object(), object()

    assert OmniRolloutPipelineBase.supports_async_chunk is True
    assert OmniRolloutPipelineBase.weight_sync_stage_ids() is None
    assert OmniRolloutPipelineBase.prepare_engine_prompt([], None, {}) is None
    assert (
        OmniRolloutPipelineBase.postprocess_agent_loop_output(
            final,
            tokenizer=None,
            response_length=8,
        )
        is final
    )
    assert OmniRolloutPipelineBase.combine_engine_outputs([final], {}) == (final, {})
    with pytest.raises(NotImplementedError, match="multiple final outputs"):
        OmniRolloutPipelineBase.combine_engine_outputs([first, final], {})
    with pytest.raises(RuntimeError, match="no outputs"):
        OmniRolloutPipelineBase.combine_engine_outputs([], {})


def test_omni_single_turn_agent_resolves_registered_pipeline_adapter():
    rollout_config = SimpleNamespace(engine_kwargs={"vllm_omni": {"pipeline_name": "qwen3_tts_rl"}})

    assert OmniSingleTurnAgentLoop._resolve_rollout_adapter(rollout_config) is Qwen3TTSRolloutAdapter

    missing_config = SimpleNamespace(engine_kwargs={"vllm_omni": {"pipeline_name": "missing"}})
    with pytest.raises(ValueError, match="requires a registered"):
        OmniSingleTurnAgentLoop._resolve_rollout_adapter(missing_config)


def test_rollout_pipeline_registers_upstream_talker(monkeypatch):
    registered_pipelines = []
    monkeypatch.setattr(
        omni_rollout_adapter,
        "register_pipeline",
        lambda pipeline: registered_pipelines.append(pipeline),
    )

    Qwen3TTSRolloutAdapter.ensure_pipeline_registered()

    assert registered_pipelines == [omni_rollout_adapter.QWEN3_TTS_RL_PIPELINE]
    assert registered_pipelines[0].model_arch == omni_rollout_adapter.QWEN3_TTS_PIPELINE.model_arch


def test_rollout_adapter_builds_unique_prompt_and_scopes_weight_sync(tmp_path):
    speaker = tmp_path / "speaker.json"
    speaker.write_text("[0.0, 1.0]")
    model_config = SimpleNamespace(
        tokenizer=_Tokenizer(),
        override_config={"tts_spk_embed_path": str(speaker), "tts_language": "Auto"},
        hf_config=SimpleNamespace(talker_config=SimpleNamespace(codec_eos_token_id=2150)),
    )

    first = Qwen3TTSRolloutAdapter.prepare_engine_prompt([1], model_config, {})
    second = Qwen3TTSRolloutAdapter.prepare_engine_prompt([2], model_config, {})

    assert first["additional_information"]["text"] == ["first text"]
    assert first["cache_salt"] != second["cache_salt"]
    assert Qwen3TTSRolloutAdapter.weight_sync_stage_ids("full") == [0]
    stages = Qwen3TTSRolloutAdapter.build_stage_configs("full")
    assert [stage.final_output_type for stage in stages if stage.final_output] == ["latent", "audio"]
    assert stages[0].sampling_constraints["min_tokens"] == 2
    assert stages[1].sync_process_input_func.endswith(".prepare_code2wav_input_for_policy_replay")


def test_code2wav_placeholder_uses_retained_policy_token_count_without_mutation():
    completion = SimpleNamespace(
        cumulative_token_ids=[101, 201, 202, 2150],
        multimodal_output=None,
    )
    source_output = SimpleNamespace(finished=True, outputs=[completion])

    prepared = prepare_code2wav_input_for_policy_replay([source_output])

    assert len(prepared) == 1
    assert len(prepared[0]["prompt_token_ids"]) == 3 * 16
    assert completion.multimodal_output is None


def test_ar_strategy_resolves_qwen3_tts_adapter(monkeypatch):
    server = SimpleNamespace(_rollout_flags={})
    strategy = ARStrategy(server)
    deploy_calls = []
    monkeypatch.setattr(
        strategy,
        "_write_deploy_config",
        lambda engine_kwargs, pipeline_name, adapter_cls, pipeline_mode: deploy_calls.append(
            (pipeline_name, adapter_cls, pipeline_mode)
        ),
    )
    engine_kwargs = {
        "output_mode": "ar",
        "pipeline_name": "qwen3_tts_rl",
        "pipeline_mode": "full",
        "async_chunk": False,
    }

    strategy.preprocess_engine_kwargs(engine_kwargs)

    assert deploy_calls == [("qwen3_tts_rl", Qwen3TTSRolloutAdapter, "full")]
    assert strategy._rollout_adapter is Qwen3TTSRolloutAdapter
    assert engine_kwargs == {"async-chunk": False}


@pytest.mark.parametrize("async_chunk", [None, True])
def test_ar_strategy_requires_non_chunked_qwen3_tts_rollout(async_chunk):
    strategy = ARStrategy(SimpleNamespace(_rollout_flags={}))
    engine_kwargs = {
        "pipeline_name": "qwen3_tts_rl",
        "pipeline_mode": "full",
    }
    if async_chunk is not None:
        engine_kwargs["async_chunk"] = async_chunk

    with pytest.raises(ValueError, match="requires async_chunk=false"):
        strategy.preprocess_engine_kwargs(engine_kwargs)


def test_rollout_adapter_requires_speaker_embedding():
    model_config = SimpleNamespace(
        tokenizer=_Tokenizer(),
        override_config={"tts_language": "Auto"},
        hf_config=SimpleNamespace(talker_config=SimpleNamespace(codec_eos_token_id=2150)),
    )

    with pytest.raises(ValueError, match="requires tts_spk_embed_path"):
        Qwen3TTSRolloutAdapter.prepare_engine_prompt([1], model_config, {})


def test_qwen3_tts_adapters_require_explicit_language(tmp_path):
    speaker = tmp_path / "speaker.json"
    speaker.write_text("[0.0, 1.0]")
    model_config = SimpleNamespace(
        tokenizer=_Tokenizer(),
        override_config={"tts_spk_embed_path": str(speaker)},
        hf_config=SimpleNamespace(talker_config=SimpleNamespace(codec_eos_token_id=2150)),
    )

    with pytest.raises(ValueError, match="supports only tts_language=Auto"):
        Qwen3TTSRolloutAdapter.prepare_engine_prompt([1], model_config, {})
    with pytest.raises(ValueError, match="supports only tts_language=Auto"):
        Qwen3TTSTalkerAdapter.configure_model(SimpleNamespace(config=SimpleNamespace()), model_config)


def _jagged(rows: list[list[int]]) -> torch.Tensor:
    """Pack per-sample token rows the way verl's collator does."""
    lengths = [len(row) for row in rows]
    return torch.nested.nested_tensor_from_jagged(
        values=torch.tensor([token for row in rows for token in row], dtype=torch.long),
        offsets=torch.tensor([0, *accumulate(lengths)]),
    )


def _packed_micro_batch(responses: list[list[int]], payloads: list[dict], *, prompts=None) -> TensorDict:
    prompts = [[0]] * len(responses) if prompts is None else prompts
    return TensorDict(
        {
            "input_ids": _jagged([prompt + response for prompt, response in zip(prompts, responses, strict=True)]),
            "prompts": _jagged(prompts),
            "responses": _jagged(responses),
            "extra_fields": NonTensorStack(*[{QWEN3_TTS_REPLAY_KEY: item} for item in payloads]),
        },
        batch_size=[len(responses)],
    )


def test_talker_adapter_passes_packed_replay_fields_to_the_actor_forward():
    responses = [[1, 1, 1], [2, 2]]
    payloads = [
        {"text_ids": [1, 2, 6], "audio_codes": torch.ones(3, 16, dtype=torch.long)},
        {"text_ids": [3, 4, 5], "audio_codes": torch.full((2, 16), 2, dtype=torch.long)},
    ]
    model_inputs = {"input_ids": torch.zeros(1, 6, dtype=torch.long)}

    prepared = Qwen3TTSTalkerAdapter.prepare_model_inputs(model_inputs, _packed_micro_batch(responses, payloads), None)

    assert prepared is model_inputs
    assert prepared["tts_sample_offsets"].tolist() == [0, 4, 7]
    assert prepared["tts_prompt_lens"].tolist() == [1, 1]
    assert prepared["tts_response_lens"].tolist() == [3, 2]
    assert [text.tolist() for text in prepared["tts_text_ids"]] == [[1, 2, 6], [3, 4, 5]]
    assert [codes.tolist() for codes in prepared["tts_audio_codes"]] == [
        payloads[0]["audio_codes"].tolist(),
        payloads[1]["audio_codes"].tolist(),
    ]


@pytest.mark.parametrize(
    ("responses", "payload_frames", "message"),
    [
        ([[1, 1, 1], [2, 2]], [3, 2], "do not match the packed prompt and response lengths"),
        ([[1, 1, 1], [2, 2]], [3, 1], "frame counts do not match the actor response lengths"),
    ],
)
def test_talker_adapter_rejects_inconsistent_packed_batches(responses, payload_frames, message):
    payloads = [
        {"text_ids": [1, 2, 6], "audio_codes": torch.ones(frames, 16, dtype=torch.long)} for frames in payload_frames
    ]
    micro_batch = _packed_micro_batch(responses, payloads)
    if message.startswith("do not match"):
        micro_batch["input_ids"] = _jagged([[0, 1, 1], [0, 2, 2]])

    with pytest.raises(RuntimeError, match=message):
        Qwen3TTSTalkerAdapter.prepare_model_inputs({"input_ids": torch.zeros(1, 6)}, micro_batch, None)


def test_talker_adapter_rejects_padded_actor_inputs():
    micro_batch = TensorDict(
        {
            "input_ids": torch.zeros(2, 4, dtype=torch.long),
            "prompts": torch.zeros(2, 1, dtype=torch.long),
            "responses": torch.ones(2, 3, dtype=torch.long),
            "extra_fields": NonTensorStack(*[{QWEN3_TTS_REPLAY_KEY: {}}] * 2),
        },
        batch_size=[2],
    )

    with pytest.raises(RuntimeError, match="must be packed"):
        Qwen3TTSTalkerAdapter.prepare_model_inputs({"input_ids": torch.zeros(1, 8)}, micro_batch, None)


def test_talker_adapter_requires_namespaced_replay_payload():
    micro_batch = TensorDict({}, batch_size=[1])

    with pytest.raises(RuntimeError, match=QWEN3_TTS_REPLAY_KEY):
        Qwen3TTSTalkerAdapter.prepare_model_inputs({"input_ids": torch.zeros(1, 4)}, micro_batch, None)


def test_rollout_adapter_combines_policy_codes_and_waveform():
    token_ids = [101, 102, 2150]
    generated = torch.arange(3 * 16, dtype=torch.long).reshape(3, 16) + 1
    generated[:, 0] = torch.tensor(token_ids)
    policy = SimpleNamespace(
        stage_id=0,
        outputs=[SimpleNamespace(token_ids=token_ids)],
        multimodal_output={"codes": {"audio": torch.cat((torch.zeros(12, 16), generated))}},
    )
    decoder = SimpleNamespace(
        stage_id=1,
        outputs=[],
        multimodal_output={"audio": torch.ones(2400), "sr": 24_000},
    )
    prompt = {"additional_information": {"text": ["first text"]}}

    selected, fields = Qwen3TTSRolloutAdapter.combine_engine_outputs([policy, decoder], prompt)

    assert selected is policy
    torch.testing.assert_close(fields["tts_audio_codes"], generated.long())
    torch.testing.assert_close(fields["audio"], torch.ones(2400))
    assert fields["audio_sample_rate"] == 24_000
    assert fields["tts_text"] == "first text"


def test_rollout_adapter_rejects_non_mono_waveform():
    token_ids = [101, 102, 2150]
    generated = torch.arange(3 * 16, dtype=torch.long).reshape(3, 16) + 1
    generated[:, 0] = torch.tensor(token_ids)
    policy = SimpleNamespace(
        stage_id=0,
        outputs=[SimpleNamespace(token_ids=token_ids)],
        multimodal_output={"codes": {"audio": torch.cat((torch.zeros(12, 16), generated))}},
    )
    decoder = SimpleNamespace(
        stage_id=1,
        outputs=[],
        multimodal_output={"audio": torch.ones(2, 2400), "sr": 24_000},
    )
    prompt = {"additional_information": {"text": ["first text"]}}

    with pytest.raises(RuntimeError, match="one-dimensional mono waveform"):
        Qwen3TTSRolloutAdapter.combine_engine_outputs([policy, decoder], prompt)


def test_rollout_adapter_prepares_actor_policy_sequence():
    codes = torch.arange(5 * 16, dtype=torch.long).reshape(5, 16)
    output = SimpleNamespace(
        prompt_ids=[9, 8],
        response_ids=[7, 6, 5, 4, 3],
        response_mask=[1] * 5,
        response_logprobs=[-0.1, -0.2, -0.3, -0.4, -0.5],
        extra_fields={
            "tts_audio_codes": codes,
            "tts_text": "first text",
            "audio": torch.ones(2400),
            "audio_sample_rate": 24_000,
        },
    )

    result = Qwen3TTSRolloutAdapter.postprocess_agent_loop_output(
        output,
        tokenizer=_Tokenizer(),
        response_length=3,
    )

    assert result is output
    assert result.prompt_ids == [0]
    assert result.response_ids == codes[:3, 0].tolist()
    assert result.response_mask == [1, 1, 1]
    assert result.response_logprobs == [-0.1, -0.2, -0.3]
    assert "tts_audio_codes" not in result.extra_fields
    assert "tts_text" not in result.extra_fields
    replay = result.extra_fields[QWEN3_TTS_REPLAY_KEY]
    torch.testing.assert_close(replay["audio_codes"], codes[:3])
    assert replay["text_ids"]
    assert result.extra_fields["audio_sample_rate"] == 24_000


def test_ar_strategy_prepares_stage_specific_sampling_params():
    class Adapter:
        @staticmethod
        def prepare_engine_prompt(**kwargs):
            return {
                "prompt_token_ids": [1, 1, 1, 1],
                "additional_information": {"text": ["hello"]},
            }

    server = SimpleNamespace(
        model_config=SimpleNamespace(),
        config=SimpleNamespace(
            max_model_len=64,
            prompt_length=16,
            response_length=8,
            repetition_penalty=1.0,
        ),
        engine=SimpleNamespace(default_sampling_params_list=[SamplingParams(), SimpleNamespace(stage="decoder")]),
    )
    strategy = ARStrategy(server)
    strategy._rollout_adapter = Adapter
    strategy._rollout_output_modalities = ["latent", "audio"]
    strategy._policy_stage_index = 0
    strategy._policy_sampling_constraints = {}

    prompt, params = strategy.preprocess_input(
        OmniRolloutRequest.from_generate_kwargs(prompt_ids=[5, 6]),
        {"temperature": 0.8, "logprobs": True},
        None,
    )

    assert prompt["additional_information"]["max_new_tokens"] == [8]
    assert len(params) == 2
    assert params[0].max_tokens == 8
    assert params[0].temperature == pytest.approx(0.8)
    assert params[0].logprobs == 0
    assert params[1].stage == "decoder"


@pytest.mark.parametrize(
    ("adapter_prompt", "message"),
    [
        ({"additional_information": {"text": ["hello"]}}, "must contain prompt_token_ids"),
        ([1, 2], "must return a dict or None"),
    ],
)
def test_ar_strategy_rejects_invalid_adapter_prompt(adapter_prompt, message):
    class Adapter:
        @staticmethod
        def prepare_engine_prompt(**kwargs):
            return adapter_prompt

    server = SimpleNamespace(
        model_config=SimpleNamespace(),
        config=SimpleNamespace(max_model_len=64, prompt_length=16, response_length=8),
    )
    strategy = ARStrategy(server)
    strategy._rollout_adapter = Adapter

    with pytest.raises((RuntimeError, TypeError), match=message):
        strategy.preprocess_input(OmniRolloutRequest.from_generate_kwargs(prompt_ids=[5, 6]), {}, None)


@pytest.mark.asyncio
async def test_ar_strategy_retains_requested_stage_outputs_and_targets_weight_sync():
    completion = SimpleNamespace(token_ids=[7], logprobs=None, finish_reason="stop", num_preempted=0)
    policy = SimpleNamespace(request_id="request-0", outputs=[completion])

    class Engine:
        def __init__(self):
            self.generate_kwargs = None
            self.rpc_kwargs = None
            self.num_stages = 1

        async def generate(self, **kwargs):
            self.generate_kwargs = kwargs
            yield policy

        async def collective_rpc(self, **kwargs):
            self.rpc_kwargs = kwargs
            return [None]

    class Adapter:
        @staticmethod
        def combine_engine_outputs(outputs, prompt):
            assert outputs == [policy]
            return policy, {"audio_sample_rate": 24_000}

    server = object.__new__(vLLMOmniHttpServer)
    server.engine = Engine()
    server.global_steps = 3
    strategy = ARStrategy(server)
    strategy._rollout_output_modalities = ["latent", "audio"]
    strategy._rollout_adapter = Adapter
    strategy._weight_sync_stage_ids = [0]
    server._generate_strategy = strategy

    result = await strategy.run_generation({"prompt_token_ids": [1]}, SamplingParams(), "request-0", None, 0)
    rpc_result = await server.collective_rpc("update_weights_from_ipc", kwargs={"base_sync_done": True})

    assert result is policy
    assert not hasattr(result, "_verl_omni_rollout_fields")
    assert strategy._rollout_fields_by_request_id == {"request-0": {"audio_sample_rate": 24_000}}
    assert server.engine.generate_kwargs["output_modalities"] == ["latent", "audio"]
    assert server.engine.rpc_kwargs["stage_ids"] == [0]
    assert rpc_result == [None]

    output = strategy.process_output(result, SamplingParams(), {})
    assert output.extra_fields == {"global_steps": 3, "audio_sample_rate": 24_000}
    assert strategy._rollout_fields_by_request_id == {}
