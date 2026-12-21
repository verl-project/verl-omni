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
"""Test Qwen-Image 2.1 conditioning layouts, target slicing, and classifier-free guidance."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from tensordict import TensorDict

from verl_omni.pipelines import QwenImage21DiffusionNFT, QwenImage21DiffusionNFTPipeline
from verl_omni.pipelines.model_base import DiffusionModelBase, VllmOmniPipelineBase
from verl_omni.pipelines.qwen_image_21_diffusion_nft.common import (
    align_prompt_tags,
    condition_target_latents,
    image_shapes,
    joint_image_mask,
)
from verl_omni.pipelines.qwen_image_21_diffusion_nft.diffusers_training_adapter import (
    QwenImage21DiffusionNFT as Adapter,
)


def batch(nrefs, condition_shape=(2, 2), target_shape=(2, 2)):
    condition_tokens = condition_shape[0] * condition_shape[1]
    target_tokens = target_shape[0] * target_shape[1]
    conditions = torch.zeros(1, 4, 3, dtype=torch.long)
    conditions[:, :nrefs] = torch.tensor([1, *condition_shape])
    image_slots = nrefs * condition_tokens // 4
    length = 3 + image_slots
    tags = torch.zeros(1, length, dtype=torch.bool)
    tags[:, :image_slots] = True
    data = TensorDict(
        {
            "condition_image_shapes": conditions,
            "target_image_shape": torch.tensor([[1, *target_shape]]),
            "condition_image_rows": torch.full((1, nrefs * condition_tokens, 64), 17.0),
            "condition_image_row_count": torch.tensor([[nrefs * condition_tokens]]),
            "prompt_token_tags": tags,
            "negative_prompt_token_tags": tags,
            "latents_clean": torch.full((1, target_tokens, 64), 2.0),
            "forward_noise": torch.full((1, target_tokens, 64), 4.0),
            "train_timesteps": torch.tensor([[500.0]]),
        },
        batch_size=[1],
    )
    return data, torch.zeros(1, length, 8), torch.ones(1, length, dtype=torch.bool)


def test_public_package_registers_both_adapters():
    assert DiffusionModelBase.get_class_by_name("QwenImage21Pipeline", "diffusion_nft") is QwenImage21DiffusionNFT
    assert VllmOmniPipelineBase.get_class("QwenImage21Pipeline", "diffusion_nft") is QwenImage21DiffusionNFTPipeline


@pytest.mark.parametrize("nrefs", range(5))
@pytest.mark.parametrize("condition_shape,target_shape", [((2, 2), (2, 2)), ((2, 4), (4, 2))])
def test_target_only_noising_and_tail_prediction(nrefs, condition_shape, target_shape):
    data, embeds, mask = batch(nrefs, condition_shape, target_shape)
    target_tokens = data["latents_clean"].shape[1]
    condition_tokens = data["condition_image_rows"].shape[1]
    scheduler = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000))
    noisy, time, context = Adapter.prepare_training_inputs(data, 0, scheduler)
    torch.testing.assert_close(noisy, torch.full_like(noisy, 3.0))
    module = Mock(config=SimpleNamespace(in_channels=64), img_in=torch.nn.Linear(64, 64, dtype=torch.float32))
    cfg = SimpleNamespace(pipeline=SimpleNamespace(true_cfg_scale=1.0))
    positive, negative = Adapter.prepare_model_inputs(module, cfg, noisy, time, embeds, mask, None, None, data, 0)
    assert negative is None and positive["kv_cache"] is None and positive["kv_cache_mode"] is None
    torch.testing.assert_close(positive["hidden_states"][:, :condition_tokens], data["condition_image_rows"])
    torch.testing.assert_close(positive["hidden_states"][:, -target_tokens:], noisy)
    torch.testing.assert_close(positive["timestep"], torch.tensor([0.5]))
    assert positive["img_shapes"] == [[(1, *condition_shape)] * nrefs + [(1, *target_shape)]]
    assert int(positive["img_mask"].sum()) == (condition_tokens + target_tokens) // 4
    module.return_value = (torch.cat([torch.full((1, condition_tokens, 64), -10.0), noisy], dim=1),)
    torch.testing.assert_close(Adapter.forward(module, cfg, positive), noisy)
    assert "_target_seq_len" in positive
    assert "_target_seq_len" not in module.call_args.kwargs


@pytest.mark.parametrize("projection_dtype", [torch.bfloat16, torch.float32])
def test_image_latents_match_projection_dtype(projection_dtype):
    data, embeds, mask = batch(1)
    scheduler = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000))
    noisy, timestep, _ = Adapter.prepare_training_inputs(data, 0, scheduler)
    module = SimpleNamespace(
        config=SimpleNamespace(in_channels=64),
        img_in=torch.nn.Linear(64, 64, dtype=projection_dtype),
    )
    cfg = SimpleNamespace(pipeline=SimpleNamespace(true_cfg_scale=1.0))

    positive, _ = Adapter.prepare_model_inputs(module, cfg, noisy, timestep, embeds, mask, None, None, data, 0)

    assert module.img_in(positive["hidden_states"]).dtype == projection_dtype
    assert noisy.dtype == positive["timestep"].dtype == torch.float32


@pytest.mark.parametrize("nrefs", [0, 1, 4])
def test_cfg_preserves_conditions_and_has_no_norm_rescale(nrefs):
    """Apply guidance to the target tokens after slicing both predictions."""
    data, embeds, mask = batch(nrefs)
    cfg = SimpleNamespace(pipeline=SimpleNamespace(true_cfg_scale=2.0))
    module = Mock(config=SimpleNamespace(in_channels=64), img_in=torch.nn.Linear(64, 64, dtype=torch.float32))
    positive, negative = Adapter.prepare_model_inputs(
        module, cfg, data["latents_clean"], data["train_timesteps"][:, 0], embeds, mask, embeds + 1, mask, data, 0
    )
    for key in ("hidden_states", "timestep", "img_mask"):
        torch.testing.assert_close(positive[key], negative[key], rtol=0, atol=0)
    assert positive["img_shapes"] == negative["img_shapes"]
    torch.testing.assert_close(negative["encoder_hidden_states"], embeds + 1)
    module.side_effect = [(torch.full((1, 4 * (nrefs + 1), 64), 3.0),), (torch.full((1, 4 * (nrefs + 1), 64), 1.0),)]
    result = Adapter.forward(module, cfg, positive, negative)
    torch.testing.assert_close(result, torch.full((1, 4, 64), 5.0))


@pytest.mark.parametrize("missing", ["embeddings", "mask"])
def test_cfg_requires_both_negative_inputs(missing):
    data, embeds, mask = batch(1)
    with pytest.raises(ValueError, match="negative prompt embeddings and masks"):
        Adapter.prepare_model_inputs(
            SimpleNamespace(config=SimpleNamespace(in_channels=64), img_in=torch.nn.Linear(64, 64)),
            SimpleNamespace(pipeline=SimpleNamespace(true_cfg_scale=2.0)),
            data["latents_clean"],
            data["train_timesteps"][:, 0],
            embeds,
            mask,
            None if missing == "embeddings" else embeds,
            None if missing == "mask" else mask,
            data,
            0,
        )


@pytest.mark.parametrize("nrefs", [0, 1, 4])
def test_training_strips_tq_padding_before_appending_target(nrefs):
    from verl_omni.trainer.diffusion.v1.tq_utils import _stack_field

    data, embeds, mask = batch(nrefs)
    conditions = data["condition_image_rows"]
    longer = torch.ones(conditions.shape[1] + 4, 64)
    data["condition_image_rows"] = _stack_field([conditions[0], longer])[:1]
    module = SimpleNamespace(config=SimpleNamespace(in_channels=64), img_in=torch.nn.Linear(64, 64))
    cfg = SimpleNamespace(pipeline=SimpleNamespace(true_cfg_scale=1.0))
    target = data["latents_clean"]
    positive, _ = Adapter.prepare_model_inputs(
        module, cfg, target, data["train_timesteps"][:, 0], embeds, mask, None, None, data, 0
    )
    torch.testing.assert_close(positive["hidden_states"], torch.cat([conditions, target], dim=1))


def test_training_rejects_mixed_reference_lengths_in_one_micro_batch():
    data, _, _ = batch(1)
    data = torch.cat([data, data])
    data["condition_image_shapes"][1] = 0
    shapes = image_shapes(data["condition_image_shapes"], data["target_image_shape"])
    with pytest.raises(ValueError, match="shared condition_image_row_count"):
        condition_target_latents(data["latents_clean"], data["condition_image_rows"], shapes, torch.tensor([[4], [0]]))


@pytest.mark.parametrize("rows,count", [(0, 0), (3, 3), (8, 8), (3, 4), (4, 8), (5, -1)])
def test_condition_latents_must_match_spatial_metadata(rows, count):
    data, _, _ = batch(1)
    shapes = image_shapes(data["condition_image_shapes"], data["target_image_shape"])
    with pytest.raises(ValueError, match="Condition latent length"):
        condition_target_latents(data["latents_clean"], torch.zeros(1, rows, 64), shapes, torch.tensor([[count]]))


@pytest.mark.parametrize("strategy,sp", [("fsdp", 1), ("fsdp2", 2)])
def test_unsupported_engine_or_sequence_parallel_fails_early(strategy, sp):
    with pytest.raises(ValueError, match="requires FSDP2 with ulysses_sequence_parallel_size=1"):
        Adapter.validate_engine_config(SimpleNamespace(strategy=strategy, ulysses_sequence_parallel_size=sp))
    Adapter.validate_engine_config(SimpleNamespace(strategy="fsdp2", ulysses_sequence_parallel_size=1))


def test_upstream_preprocessor_rejects_more_than_the_max_images(tmp_path):
    from vllm_omni.diffusion.models.qwen_image_21.pipeline_qwen_image_21 import (
        MAX_QWEN_IMAGE_21_INPUT_IMAGES,
        get_qwen_image_21_pre_process_func,
    )

    (tmp_path / "vae").mkdir()
    (tmp_path / "vae" / "config.json").write_text("{}")
    preprocess = get_qwen_image_21_pre_process_func(SimpleNamespace(model=str(tmp_path)))
    request = SimpleNamespace(
        prompt={"multi_modal_data": {"image": [object()] * (MAX_QWEN_IMAGE_21_INPUT_IMAGES + 1)}},
        sampling_params=SimpleNamespace(true_cfg_scale=1.0, sigmas=None, extra_args={}),
    )
    with pytest.raises(ValueError, match=f"At most {MAX_QWEN_IMAGE_21_INPUT_IMAGES}"):
        preprocess(request)


def test_rollout_rejects_more_than_four_reference_images_before_denoising():
    """The vLLM-Omni preprocessor passes up to ten images; the four-slot NFT layout must refuse them first."""
    from verl_omni.pipelines.qwen_image_21_diffusion_nft.vllm_omni_rollout_adapter import (
        QwenImage21DiffusionNFTPipeline,
    )

    pipeline = object.__new__(QwenImage21DiffusionNFTPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._prepare_generation_context = Mock()
    pipeline.diffuse = Mock()
    sample = SimpleNamespace(
        true_cfg_scale=1.0, height=32, width=32, num_outputs_per_prompt=1, num_inference_steps=1, sigmas=None
    )
    req = SimpleNamespace(
        prompts=[
            {"prompt_ids": [1], "multi_modal_data": {"image": [object()] * 5}, "extra_args": {"prompt_text": "x"}}
        ],
        requests=[SimpleNamespace(request_id="first", sampling_params=sample)],
        sampling_params_list=[sample],
        num_reqs=1,
        request_ids=["first"],
        is_dummy_run=lambda: False,
    )
    with pytest.raises(ValueError, match="at most four reference images"):
        pipeline.forward(req)
    pipeline._prepare_generation_context.assert_not_called()
    pipeline.diffuse.assert_not_called()


def test_missing_slots_and_padding_slots_are_rejected():
    data, _, mask = batch(1)
    shapes = image_shapes(data["condition_image_shapes"], data["target_image_shape"])
    tags = torch.zeros_like(data["prompt_token_tags"])
    with pytest.raises(ValueError, match="slots do not match"):
        joint_image_mask(tags, mask, shapes, 4)
    tags[:, -1] = True
    mask[:, -1] = False
    with pytest.raises(ValueError, match="padding"):
        joint_image_mask(tags, mask, shapes, 4)


def test_noncontiguous_reference_slots_rejected():
    data, _, _ = batch(2)
    data["condition_image_shapes"][:, 0] = 0
    with pytest.raises(ValueError, match="contiguous"):
        image_shapes(data["condition_image_shapes"], data["target_image_shape"])


def test_unpadding_preserves_image_slots():
    tags = torch.tensor([[0, 1, 0, 0, 0]], dtype=torch.bool)
    mask = torch.tensor([[1, 1, 1]], dtype=torch.bool)
    torch.testing.assert_close(align_prompt_tags(tags, mask), tags[:, :3])
    tags[:, -1] = True
    with pytest.raises(ValueError, match="removed"):
        align_prompt_tags(tags, mask)


@pytest.mark.parametrize("rows", [0, 16, 64])
def test_condition_rows_survive_padding_and_nested_transport(rows):
    from verl_omni.agent_loop.diffusion_agent_loop import _pad_reference_rows
    from verl_omni.workers.engine.fsdp.diffusers_impl import DiffusersFSDPEngine
    from verl_omni.workers.utils.padding import embeds_padding_2_no_padding

    original = torch.arange(rows * 64, dtype=torch.float32).reshape(1, rows, 64)
    padded, masks = _pad_reference_rows("condition_image_rows", [original], [torch.tensor([[rows]])], target_length=128)
    data = TensorDict({"condition_image_rows": padded[0], "condition_image_rows_mask": masks[0]}, batch_size=[1])
    data = embeds_padding_2_no_padding(data)
    restored, mask = DiffusersFSDPEngine._unpad_nested_embeds(
        data["condition_image_rows"], data["condition_image_rows_mask"]
    )
    torch.testing.assert_close(restored, original, atol=0, rtol=0)
    assert mask.shape == (1, rows) and mask.all()


@pytest.mark.parametrize("nrefs", [0, 1, 4])
@pytest.mark.parametrize("cfg_scale", [1.0, 3.0])
@pytest.mark.parametrize("preview_request", [None, "first", "second"])
def test_rollout_splits_training_metadata_with_its_request(nrefs, cfg_scale, preview_request):
    """Keep each request's latents, embeddings, and conditions together across samples."""
    from vllm_omni.diffusion.data import DiffusionOutput

    from verl_omni.pipelines.qwen_image_21_diffusion_nft.vllm_omni_rollout_adapter import (
        QwenImage21DiffusionNFTPipeline,
    )

    pipeline = object.__new__(QwenImage21DiffusionNFTPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.vae_scale_factor = 16
    pipeline._attention_kwargs = {"attn_path": "mask"}
    values = torch.arange(4, dtype=torch.float32).view(4, 1, 1)
    latents = values.expand(4, 4, 64).clone()
    context = {
        "prompt_embeds": values.expand(4, 3 + nrefs, 8).clone(),
        "prompt_embeds_mask": torch.ones(4, 3 + nrefs, dtype=torch.bool),
        "negative_prompt_embeds": None,
        "negative_prompt_embeds_mask": None,
        "image_pad_mask": torch.zeros(4, 3 + nrefs, dtype=torch.bool),
        "negative_image_pad_mask": None,
        "img_mask": torch.ones(4, 4 + nrefs, dtype=torch.bool),
        "negative_img_mask": None,
        "latents": latents,
        "image_latents": values.expand(4, 4 * nrefs, 64).clone() if nrefs else None,
        "img_shapes": [[(1, 2, 2)] * (1 + nrefs) for _ in range(2)],
        "timesteps": torch.tensor([500.0]),
        "do_true_cfg": False,
    }
    pipeline._prepare_generation_context = Mock(return_value=context)
    pipeline.diffuse = Mock(return_value=latents)
    decoded = values.expand(4, 4, 32, 32).clone() / 3
    pipeline._decode_latents = Mock(
        side_effect=lambda _latents, _height, _width, output_type: DiffusionOutput(
            output=decoded if output_type == "pil" else latents
        )
    )
    request_ids = ["first", "second"]
    samples = [
        SimpleNamespace(
            true_cfg_scale=cfg_scale,
            height=32,
            width=32,
            num_outputs_per_prompt=2,
            num_inference_steps=1,
            sigmas=None,
            max_sequence_length=8,
            output_type="latent",
            extra_args={"requested_outputs": ["image_preview"]} if request_id == preview_request else {},
        )
        for request_id in request_ids
    ]
    req = SimpleNamespace(
        prompts=[
            {"prompt_ids": [1], "extra_args": {"prompt_text": "first", "negative_prompt_text": "blur"}},
            {"prompt_ids": [2], "extra_args": {"prompt_text": "second", "negative_prompt_text": ""}},
        ],
        requests=[
            SimpleNamespace(request_id=request_id, sampling_params=sampling)
            for request_id, sampling in zip(request_ids, samples, strict=True)
        ],
        sampling_params_list=samples,
        num_reqs=2,
        request_ids=request_ids,
        is_dummy_run=lambda: False,
        collate_request_generators=lambda *args: None,
        collate_request_tensors=lambda *args: None,
    )
    outputs = pipeline.forward(req)
    assert len(outputs) == 2
    pipeline._decode_latents.assert_called_once_with(latents, 32, 32, "pil" if preview_request else "latent")
    prepared = pipeline._prepare_generation_context.call_args.kwargs
    assert prepared["prompt"] == ["first", "second"]
    assert prepared["negative_prompt"] == (["blur", ""] if cfg_scale > 1 else None)
    assert pipeline.diffuse.call_args.kwargs["additional_transformer_kwargs"]["kv_cache"] is None
    for index, output in enumerate(outputs):
        metadata = output.output["metadata"]
        rows = slice(index * 2, index * 2 + 2)
        torch.testing.assert_close(metadata["rl"]["latents_clean"], latents[rows], atol=0, rtol=0)
        torch.testing.assert_close(metadata["prompt_embeddings"]["prompt_embeds"], context["prompt_embeds"][rows])
        assert metadata["rl"]["condition_image_rows"].shape == (2, nrefs * 4, 64)
        assert metadata["rl"]["condition_image_row_count"].tolist() == [[nrefs * 4], [nrefs * 4]]
        assert metadata["rl"]["condition_image_shapes"][:, :nrefs].tolist() == [[[1, 2, 2]] * nrefs] * 2
        for sample_index, artifacts in enumerate(output.output["payload"]["image"]):
            assert ("image_preview" in artifacts) == (preview_request is not None)
            if preview_request is not None:
                pixels = ((decoded[2 * index + sample_index] / 2 + 0.5) * 255).round().to(torch.uint8)
                torch.testing.assert_close(artifacts["image_preview"], pixels, atol=0, rtol=0)
