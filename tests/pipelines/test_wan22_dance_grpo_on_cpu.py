# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm_omni.diffusion.cache.prompt_embed_cache import install_prompt_embed_cache
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

import verl_omni.pipelines.wan22_dance_grpo.vllm_omni_rollout_adapter as wan22_adapter
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.pipelines.wan22_dance_grpo.diffusers_training_adapter import Wan22DanceGRPO
from verl_omni.pipelines.wan22_dance_grpo.vllm_omni_rollout_adapter import (
    Wan22DanceGRPOPipelineWithLogProb,
    _unwrap_single_request,
    _validate_wan_rollout_inputs,
)


def test_wan22_training_true_cfg_requires_negative_embeds() -> None:
    with pytest.raises(ValueError, match="requires negative prompt embeds"):
        Wan22DanceGRPO.prepare_model_inputs(
            module=None,
            model_config=SimpleNamespace(pipeline={"true_cfg_scale": 2.0}),
            latents=torch.zeros(1, 2, 1, 1, 1, 1),
            timesteps=torch.ones(1, 1),
            prompt_embeds=torch.ones(1, 1, 1),
            prompt_embeds_mask=None,
            negative_prompt_embeds=None,
            negative_prompt_embeds_mask=None,
            micro_batch=None,
            step=0,
        )


def _with_attr(obj, **attrs):
    for name, value in attrs.items():
        setattr(obj, name, value)
    return obj


def _make_wan_prepare_inputs(latents_dtype: torch.dtype, embeds_dtype: torch.dtype):
    timesteps = torch.tensor([[1000.0, 978.2608642578125, 952.3810424804688]], dtype=torch.float32)
    latents = torch.ones(1, 3, 16, 1, 2, 2, dtype=latents_dtype)
    prompt_embeds = torch.ones(1, 4, 8, dtype=embeds_dtype)
    prompt_mask = torch.tensor([[1, 1, 0, 0]], dtype=torch.long)
    neg_embeds = torch.full((1, 4, 8), 2.0, dtype=embeds_dtype)
    neg_mask = torch.tensor([[1, 0, 0, 0]], dtype=torch.long)
    return latents, timesteps, prompt_embeds, prompt_mask, neg_embeds, neg_mask


def test_wan22_training_prepare_model_inputs_preserves_fractional_timesteps() -> None:
    timesteps = torch.tensor([[1000.0, 978.2608642578125, 952.3810424804688]], dtype=torch.float32)
    prompt_embeds = torch.ones(1, 4, 8, dtype=torch.bfloat16)
    neg_embeds = torch.zeros(1, 4, 8, dtype=torch.bfloat16)
    model_inputs, negative_model_inputs = Wan22DanceGRPO.prepare_model_inputs(
        module=None,
        model_config=SimpleNamespace(pipeline={"true_cfg_scale": 5.0}),
        latents=torch.zeros(1, 3, 16, 1, 2, 2, dtype=torch.bfloat16),
        timesteps=timesteps,
        prompt_embeds=prompt_embeds,
        prompt_embeds_mask=None,
        negative_prompt_embeds=neg_embeds,
        negative_prompt_embeds_mask=None,
        micro_batch=None,
        step=1,
    )

    assert model_inputs["timestep"].dtype == torch.float32
    assert negative_model_inputs["timestep"].dtype == torch.float32
    torch.testing.assert_close(model_inputs["timestep"], timesteps[:, 1], rtol=0, atol=0)
    torch.testing.assert_close(negative_model_inputs["timestep"], timesteps[:, 1], rtol=0, atol=0)


def test_wan22_fsdp_cast_forward_inputs_hook_defaults() -> None:
    assert DiffusionModelBase.fsdp_cast_forward_inputs() is True
    assert Wan22DanceGRPO.fsdp_cast_forward_inputs() is False


@pytest.mark.parametrize(
    "module_factory",
    [
        # model_dtype=bfloat16: parameter / .dtype reports bfloat16
        lambda: torch.nn.Linear(4, 4, dtype=torch.bfloat16),
        # model_dtype=float32 + FSDP param_dtype=bfloat16 via engine stamp
        lambda: _with_attr(torch.nn.Linear(4, 4, dtype=torch.float32), _verl_fsdp_param_dtype=torch.bfloat16),
        # model_dtype=float32 + FSDP1 mixed_precision.param_dtype=bfloat16
        lambda: _with_attr(
            torch.nn.Linear(4, 4, dtype=torch.float32),
            mixed_precision=SimpleNamespace(param_dtype=torch.bfloat16),
        ),
        # model_dtype=float32 + FSDP2 _get_fsdp_state()._mp_policy.param_dtype=bfloat16
        lambda: _with_attr(
            torch.nn.Linear(4, 4, dtype=torch.float32),
            _get_fsdp_state=lambda: SimpleNamespace(_mp_policy=SimpleNamespace(param_dtype=torch.bfloat16)),
        ),
        # FSDP2 state lookup raising falls back cleanly to module.dtype / param dtype
        lambda: _with_attr(
            torch.nn.Linear(4, 4, dtype=torch.bfloat16),
            _get_fsdp_state=lambda: (_ for _ in ()).throw(RuntimeError("no fsdp state")),
        ),
    ],
)
def test_wan22_training_prepare_model_inputs_casts_activations_preserves_timestep(module_factory) -> None:
    module = module_factory()
    latents, timesteps, prompt_embeds, prompt_mask, neg_embeds, neg_mask = _make_wan_prepare_inputs(
        latents_dtype=torch.float32,
        embeds_dtype=torch.bfloat16,
    )
    model_inputs, negative_model_inputs = Wan22DanceGRPO.prepare_model_inputs(
        module=module,
        model_config=SimpleNamespace(pipeline={"true_cfg_scale": 5.0}),
        latents=latents,
        timesteps=timesteps,
        prompt_embeds=prompt_embeds,
        prompt_embeds_mask=prompt_mask,
        negative_prompt_embeds=neg_embeds,
        negative_prompt_embeds_mask=neg_mask,
        micro_batch=None,
        step=1,
    )

    assert model_inputs["hidden_states"].dtype == torch.bfloat16
    assert model_inputs["encoder_hidden_states"].dtype == torch.bfloat16
    assert negative_model_inputs["hidden_states"].dtype == torch.bfloat16
    assert negative_model_inputs["encoder_hidden_states"].dtype == torch.bfloat16
    assert model_inputs["timestep"].dtype == torch.float32
    assert negative_model_inputs["timestep"].dtype == torch.float32
    torch.testing.assert_close(model_inputs["timestep"], timesteps[:, 1], rtol=0, atol=0)
    torch.testing.assert_close(negative_model_inputs["timestep"], timesteps[:, 1], rtol=0, atol=0)
    # Masks are still applied before casting to bfloat16.
    assert model_inputs["encoder_hidden_states"][0, 2:].abs().max().item() == 0.0
    assert model_inputs["encoder_hidden_states"][0, :2].min().item() == 1.0
    assert negative_model_inputs["encoder_hidden_states"][0, 1:].abs().max().item() == 0.0
    assert negative_model_inputs["encoder_hidden_states"][0, 0].min().item() == 2.0


def test_wan22_dance_grpo_unwraps_vllm_omni_request_batch() -> None:
    request = SimpleNamespace(prompt={}, sampling_params=SimpleNamespace())
    request_batch = DiffusionRequestBatch(requests=[request])

    assert _unwrap_single_request(request_batch) is request
    assert _unwrap_single_request(request) is request


def test_wan22_dance_grpo_rejects_packed_request_batch() -> None:
    request_batch = DiffusionRequestBatch(requests=[SimpleNamespace(), SimpleNamespace()])

    with pytest.raises(ValueError, match="expects one request, got 2"):
        _unwrap_single_request(request_batch)


def test_wan22_dance_grpo_validates_token_prompt_contract() -> None:
    _validate_wan_rollout_inputs(
        prompt_ids=torch.tensor([1, 2, 3]),
        negative_prompt_ids=None,
        height=704,
        width=1280,
        prompt_embeds=None,
        negative_prompt_embeds=None,
    )

    with pytest.raises(ValueError, match="both `prompt_ids` and `prompt_embeds`"):
        _validate_wan_rollout_inputs(
            prompt_ids=torch.tensor([1, 2, 3]),
            negative_prompt_ids=None,
            height=704,
            width=1280,
            prompt_embeds=torch.randn(1, 3, 8),
            negative_prompt_embeds=None,
        )


@pytest.fixture
def wan_rollout(monkeypatch):
    pipeline = object.__new__(Wan22DanceGRPOPipelineWithLogProb)
    pipeline.device = torch.device("cpu")
    pipeline.transformer_config = SimpleNamespace(patch_size=(1, 2), in_channels=4)
    pipeline.vae_scale_factor_spatial = 8
    pipeline.vae_scale_factor_temporal = 4
    pipeline.transformer = SimpleNamespace(dtype=torch.float32)
    pipeline.transformer_2 = None
    pipeline.text_encoder = MagicMock(
        dtype=torch.float32,
        side_effect=lambda ids, mask: SimpleNamespace(last_hidden_state=(ids * mask).unsqueeze(-1).float()),
    )
    pipeline.boundary_ratio = None
    pipeline.expand_timesteps = False
    pipeline.scheduler = SimpleNamespace(
        set_timesteps=MagicMock(),
        timesteps=torch.tensor([900.0, 500.0]),
        config=SimpleNamespace(num_train_timesteps=1000),
    )

    latents = torch.zeros(1, 4, 2, 4, 6)
    pipeline.prepare_latents = MagicMock(return_value=latents)
    trajectory_latents = torch.zeros(1, 2, 4, 2, 4, 6)
    trajectory_log_probs = torch.zeros(1, 2)
    trajectory_timesteps = torch.tensor([[900.0, 500.0]])
    pipeline.diffuse = MagicMock(return_value=(latents, trajectory_latents, trajectory_log_probs, trajectory_timesteps))

    expected = DiffusionOutput(output=latents)
    rollout_output = MagicMock(return_value=expected)
    monkeypatch.setattr(wan22_adapter, "rollout_output", rollout_output)
    monkeypatch.setattr(wan22_adapter, "seed_from_prompt_ids", lambda **_: 321)
    monkeypatch.setattr(
        wan22_adapter,
        "current_omni_platform",
        SimpleNamespace(is_available=lambda: False),
    )

    return pipeline


def test_wan22_dance_grpo_forward_accepts_vllm_omni_request_batch(wan_rollout) -> None:
    sampling_params = OmniDiffusionSamplingParams(
        height=64,
        width=96,
        num_frames=5,
        num_inference_steps=2,
        guidance_scale=1.0,
        output_type="latent",
        seed=123,
        max_sequence_length=4,
        extra_args={"global_steps": 7},
    )
    request = OmniDiffusionRequest(
        request_id="wan22-request",
        prompt={"prompt_token_ids": [11, 12, 13]},
        sampling_params=sampling_params,
    )
    request_batch = DiffusionRequestBatch(requests=[request])

    pipeline = wan_rollout
    prompt_embeds = torch.zeros(1, 4, 8)
    prompt_mask = torch.ones(1, 4, dtype=torch.long)
    pipeline.encode_prompt = MagicMock(return_value=(prompt_embeds, prompt_mask))
    output = pipeline.forward(
        request_batch,
        height=128,
        width=128,
        frame_num=9,
        output_type="np",
    )

    assert output.output["metadata"]["media_artifacts"]["primary"] == "video_latent"
    torch.testing.assert_close(
        output.output["payload"]["video"][0]["video_latent"], pipeline.prepare_latents.return_value[0]
    )
    encoded_prompt_ids = pipeline.encode_prompt.call_args.kwargs["prompt_ids"]
    assert encoded_prompt_ids.tolist() == [11, 12, 13]
    prepare_kwargs = pipeline.prepare_latents.call_args.kwargs
    assert prepare_kwargs["height"] == 64
    assert prepare_kwargs["width"] == 96
    assert prepare_kwargs["num_frames"] == 5
    assert prepare_kwargs["generator"].initial_seed() == 321
    pipeline.diffuse.assert_called_once()
    wan22_adapter.rollout_output.assert_called_once_with(
        media=None,
        media_key="video",
        trajectory_latents=pipeline.diffuse.return_value[1],
        trajectory_log_probs=pipeline.diffuse.return_value[2],
        trajectory_timesteps=pipeline.diffuse.return_value[3],
        prompt_embeddings={
            "prompt_embeds": prompt_embeds,
            "prompt_embeds_mask": prompt_mask,
            "negative_prompt_embeds": None,
            "negative_prompt_embeds_mask": None,
        },
        to_cpu=True,
    )


def _run_wan_prompt(pipeline, seed, **prompt):
    sampling = OmniDiffusionSamplingParams(
        height=64,
        width=96,
        num_frames=5,
        num_inference_steps=2,
        guidance_scale=2.0,
        seed=seed,
        output_type="latent",
        max_sequence_length=4,
    )
    request = OmniDiffusionRequest(request_id=f"wan-{seed}", prompt=deepcopy(prompt), sampling_params=sampling)
    pipeline.forward(request)
    return wan22_adapter.rollout_output.call_args.kwargs["prompt_embeddings"]


@pytest.mark.parametrize("ids, negative_ids", [([2, 3], [7, 8]), ([2, 3], []), ([[2, 3]], [[]])])
def test_wan22_forward_reuses_prompt_encodings(wan_rollout, ids, negative_ids):
    cache = install_prompt_embed_cache(wan_rollout, enabled=False)
    prompt = {"prompt_ids": ids, "negative_prompt_ids": negative_ids}
    expected = _run_wan_prompt(wan_rollout, seed=41, **prompt)
    cache.enabled = True
    for seed in (42, 43):
        actual = _run_wan_prompt(wan_rollout, seed=seed, **prompt)
        for name, tensor in expected.items():
            torch.testing.assert_close(actual[name], tensor, rtol=0, atol=0)
        assert wan_rollout.text_encoder.call_count == 4
    assert (cache.misses, cache.hits, cache.bypassed) == (2, 2, 0)

    if negative_ids in ([], [[]]):
        neg_ids, neg_mask = wan_rollout.text_encoder.call_args.args
        torch.testing.assert_close(neg_ids, torch.zeros(1, 2, dtype=torch.long))
        torch.testing.assert_close(neg_mask, torch.zeros(1, 2, dtype=torch.bool))
        torch.testing.assert_close(actual["negative_prompt_embeds"], torch.zeros(1, 4, 1), rtol=0, atol=0)
        torch.testing.assert_close(actual["negative_prompt_embeds_mask"], torch.ones(1, 4, dtype=torch.long))


def test_wan22_forward_keys_on_mask_values(wan_rollout):
    cache = install_prompt_embed_cache(wan_rollout)
    prompt = {"prompt_ids": [2, 3], "negative_prompt_ids": [7, 8]}
    first = _run_wan_prompt(wan_rollout, seed=42, prompt_mask=[1, 1], **prompt)
    changed = _run_wan_prompt(wan_rollout, seed=43, prompt_mask=[1, 0], **prompt)
    assert first["prompt_embeds"][0, 1, 0].item() == 3
    assert changed["prompt_embeds"][0, 1, 0].item() == 0
    assert (cache.misses, cache.hits, cache.bypassed) == (3, 1, 0)
    assert wan_rollout.text_encoder.call_count == 3


@pytest.mark.parametrize(
    "ids, negative_ids, bypasses",
    [(torch.tensor([2, 3]), [], 2), ([2, 3], torch.tensor([], dtype=torch.long), 1)],
)
def test_wan22_forward_preserves_empty_negative_tensor_bypass(wan_rollout, ids, negative_ids, bypasses):
    cache = install_prompt_embed_cache(wan_rollout)
    result = _run_wan_prompt(wan_rollout, seed=42, prompt_ids=ids, negative_prompt_ids=negative_ids)
    torch.testing.assert_close(result["negative_prompt_embeds"], torch.zeros(1, 4, 1), rtol=0, atol=0)
    assert cache.bypassed == bypasses


def test_wan22_encode_prompt_requires_ids_or_embeds(wan_rollout) -> None:
    with pytest.raises(ValueError, match="`prompt_ids` must be provided when `prompt_embeds` is None"):
        wan_rollout.encode_prompt(prompt_ids=None, prompt_embeds=None)


def test_wan22_encode_prompt_keeps_tensor_and_precomputed_bypasses(wan_rollout):
    pipeline = wan_rollout
    cache = install_prompt_embed_cache(pipeline)
    ids = [[1, 2, 3], [4, 5, 6]]
    mask = [[1, 1, 0], [1, 1, 1]]
    options = {"num_videos_per_prompt": 2, "max_sequence_length": 2}
    expected = pipeline.encode_prompt(torch.tensor(ids), torch.tensor(mask), **options)
    for _ in range(2):
        embeds, output_mask = pipeline.encode_prompt(ids, mask, **options)
        torch.testing.assert_close(embeds, expected[0], rtol=0, atol=0)
        torch.testing.assert_close(output_mask, expected[1], rtol=0, atol=0)
    for _ in range(2):
        pipeline.encode_prompt(ids, torch.tensor(mask), **options)
    precomputed, _ = pipeline.encode_prompt(None, prompt_embeds=embeds)
    assert precomputed is embeds
    assert (cache.misses, cache.hits, cache.bypassed) == (1, 1, 4)
    assert pipeline.text_encoder.call_count == 4
