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
"""CPU tests for the Boogu-Image DiffusionNFT adapters."""

import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import torch
from tensordict import TensorDict
from verl.utils.tensor import tensordict_utils as tu


@pytest.fixture(scope="module")
def adapters():
    """Load real Boogu modules while isolating unrelated rollout imports."""
    root = Path(__file__).resolve().parents[2] / "verl_omni"
    with patch.dict(sys.modules):
        for name in list(sys.modules):
            if name == "verl_omni" or name.startswith("verl_omni.pipelines"):
                del sys.modules[name]
        package = ModuleType("verl_omni")
        package.__path__ = [str(root)]
        sys.modules[package.__name__] = package
        for directory in (root / "pipelines").iterdir():
            if not (directory / "__init__.py").is_file():
                continue
            if directory.name in {"boogu_image_diffusion_nft", "schedulers"}:
                continue
            name = f"verl_omni.pipelines.{directory.name}"
            package = ModuleType(name)
            package.__path__ = [str(directory)]
            package.__all__ = []
            sys.modules[name] = package
        pipelines = importlib.import_module("verl_omni.pipelines")
        yield SimpleNamespace(
            pipelines=pipelines,
            adapter=pipelines.BooguImageDiffusionNFT,
            base=importlib.import_module("verl_omni.pipelines.model_base").DiffusionModelBase,
            common=importlib.import_module("verl_omni.pipelines.boogu_image_flow_grpo.common"),
            flow=importlib.import_module("verl_omni.pipelines.boogu_image_flow_grpo.diffusers_training_adapter"),
            nft=importlib.import_module("verl_omni.pipelines.boogu_image_diffusion_nft.diffusers_training_adapter"),
            rollout=pipelines.BooguImageDiffusionNFTPipeline,
            rollout_base=importlib.import_module("verl_omni.pipelines.model_base").VllmOmniPipelineBase,
            flow_rollout=importlib.import_module(
                "verl_omni.pipelines.boogu_image_flow_grpo.vllm_omni_rollout_adapter"
            ).BooguImagePipelineWithLogProb,
            config=importlib.import_module("verl_omni.workers.config"),
        )


def _model_config(adapters, guidance_scale=1.0):
    config = object.__new__(adapters.config.DiffusionModelConfig)
    object.__setattr__(config, "architecture", "BooguImagePipeline")
    object.__setattr__(config, "algorithm", "diffusion_nft")
    object.__setattr__(config, "external_lib", None)
    object.__setattr__(config, "pipeline", adapters.config.DiffusionPipelineConfig(guidance_scale=guidance_scale))
    return config


def test_registered_for_boogu_image_diffusion_nft(adapters):
    assert adapters.base.get_class_by_name("BooguImagePipeline", "diffusion_nft") is adapters.adapter
    assert adapters.base.get_class(_model_config(adapters)) is adapters.adapter
    assert "BooguImageDiffusionNFT" in adapters.pipelines.__all__


def test_rollout_registered_for_boogu_image_diffusion_nft(adapters):
    assert adapters.rollout_base.get_class("BooguImagePipeline", "diffusion_nft") is adapters.rollout
    assert adapters.rollout_base.get_class("BooguImagePipeline", "flow_grpo") is adapters.flow_rollout
    assert "BooguImageDiffusionNFTPipeline" in adapters.pipelines.__all__


def test_rollout_supports_request_batching(adapters):
    assert adapters.rollout.supports_request_batch is True


def test_rollout_inherits_boogu_pipeline_and_media_contract(adapters):
    assert issubclass(adapters.rollout, adapters.flow_rollout)
    assert "diffusion_io_spec" not in adapters.rollout.__dict__
    assert adapters.rollout.diffusion_io_spec is adapters.flow_rollout.diffusion_io_spec


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("guidance_scale", [1.0, 4.0])
@pytest.mark.parametrize("output_mode", ["latent", "decoded", "latent_preview"])
def test_rollout_returns_clean_latents_with_deterministic_cfg_steps(adapters, packed, guidance_scale, output_mode):
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    rollout_module = importlib.import_module(adapters.rollout.__module__)
    batch_size = 2 if packed else 1
    pipeline = object.__new__(adapters.rollout)
    pipeline.device = torch.device("cpu")
    pipeline.transformer = SimpleNamespace(in_channels=3, axes_dim_rope=[4, 2, 2], axes_lens=[8, 8, 8])
    pipeline._boogu_scheduler = None
    pipeline._extract_reference_images = lambda prompts: (None, [None] * len(prompts))
    pipeline._resolve_output_size = lambda height, width: (height, width, height, width)
    embeds = torch.ones(batch_size, 3, 8, dtype=torch.bfloat16)
    mask = torch.ones(batch_size, 3, dtype=torch.bool)
    pipeline.encode_prompt = MagicMock(side_effect=[(embeds, mask), (embeds * 0, mask)])
    pipeline.prepare_latents = MagicMock(return_value=torch.zeros(batch_size, 3, 2, 2))
    pipeline.vae = SimpleNamespace(
        dtype=torch.float32,
        config=SimpleNamespace(scaling_factor=None, shift_factor=None),
        decode=MagicMock(return_value=(torch.zeros(batch_size, 3, 2, 2),)),
    )
    positive = torch.full((batch_size, 3, 2, 2), 2.0, dtype=torch.bfloat16)
    negative = torch.ones_like(positive)
    pipeline.predict = MagicMock(side_effect=[positive, negative] * 2 if guidance_scale > 1 else [positive] * 2)

    def step(velocity, timestep, sample, **kwargs):
        assert sample.dtype == velocity.dtype == torch.float32
        assert kwargs["noise_level"] == 0.0
        assert kwargs["return_logprobs"] is False
        return sample - 0.5 * velocity, None, None, None

    pipeline.scheduler = SimpleNamespace(
        timesteps=torch.tensor([750.0, 250.0]),
        config=SimpleNamespace(num_train_timesteps=1000),
        set_begin_index=MagicMock(),
        step=MagicMock(side_effect=step),
    )
    requests = [
        OmniDiffusionRequest(
            request_id=str(index),
            prompt={"prompt_token_ids": [1, 2, 3], "negative_prompt_ids": [3, 2, 1]},
            sampling_params=OmniDiffusionSamplingParams(
                height=16,
                width=16,
                num_inference_steps=2,
                guidance_scale=guidance_scale,
                output_type="pt" if output_mode == "decoded" else "latent",
                extra_args={"requested_outputs": ["image_preview"]}
                if output_mode == "latent_preview" and index == batch_size - 1
                else {},
                seed=index,
            ),
        )
        for index in range(batch_size)
    ]
    with (
        patch.object(rollout_module, "configure_boogu_sde_timesteps"),
        patch.object(rollout_module, "get_boogu_freqs_real", return_value=None),
    ):
        result = pipeline.forward(DiffusionRequestBatch(requests=requests) if packed else requests[0])

    outputs = result if packed else [result]
    assert len(outputs) == batch_size
    # Raw BOOGU velocity is 2 (unguided) or 2 + 3 * (2 - 1) = 5 (CFG).
    # Two Euler steps of length -0.5 on its negation produce clean values 2/5.
    expected = 5.0 if guidance_scale > 1 else 2.0
    for output in outputs:
        rl = output.output["metadata"]["rl"]
        torch.testing.assert_close(rl["latents_clean"], torch.full((1, 3, 2, 2), expected))
        torch.testing.assert_close(rl["train_timesteps"], torch.tensor([[750.0, 250.0]]))
        declaration = output.output["metadata"]["media_artifacts"]
        assert declaration["primary"] == ("image_preview" if output_mode == "decoded" else "image_latent")
        assert declaration["specs"]["image_latent"]["layout"] == "CHW"
        payload = output.output["payload"]["image"][0]
        torch.testing.assert_close(payload["image_latent"], torch.full((3, 2, 2), expected))
        if output_mode == "latent":
            assert declaration["preview"] is None
            assert set(payload) == {"image_latent"}
        else:
            assert declaration["preview"] == "image_preview"
            torch.testing.assert_close(payload["image_preview"], torch.full((3, 2, 2), 128, dtype=torch.uint8))
        assert output.trajectory_latents is None
        assert output.trajectory_log_probs is None
    if output_mode == "latent":
        pipeline.vae.decode.assert_not_called()
    else:
        pipeline.vae.decode.assert_called_once()
    times = [args.args[0].item() for args in pipeline.predict.call_args_list]
    assert times == ([0.25, 0.25, 0.75, 0.75] if guidance_scale > 1 else [0.25, 0.75])


def test_rollout_raises_when_cfg_active_without_negative_prompt_ids(adapters):
    """A guided rollout with no negative prompt must error, not sample unguided.

    `do_cfg` used to fold the negative-prompt check into the guidance check, so a dataset
    without `negative_prompt` silently produced unguided samples while the config still
    said `guidance_scale=4.0`.
    """
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    rollout_module = importlib.import_module(adapters.rollout.__module__)
    pipeline = object.__new__(adapters.rollout)
    pipeline.device = torch.device("cpu")
    pipeline.transformer = SimpleNamespace(in_channels=3, axes_dim_rope=[4, 2, 2], axes_lens=[8, 8, 8])
    pipeline._boogu_scheduler = None
    pipeline._extract_reference_images = lambda prompts: (None, [None] * len(prompts))
    pipeline._resolve_output_size = lambda height, width: (height, width, height, width)
    embeds = torch.ones(1, 3, 8, dtype=torch.bfloat16)
    mask = torch.ones(1, 3, dtype=torch.bool)
    pipeline.encode_prompt = MagicMock(return_value=(embeds, mask))
    pipeline.prepare_latents = MagicMock(return_value=torch.zeros(1, 3, 2, 2))
    pipeline.predict = MagicMock(return_value=torch.ones(1, 3, 2, 2, dtype=torch.bfloat16))
    pipeline.scheduler = SimpleNamespace(
        timesteps=torch.tensor([750.0, 250.0]),
        config=SimpleNamespace(num_train_timesteps=1000),
        set_begin_index=MagicMock(),
        step=MagicMock(return_value=(torch.zeros(1, 3, 2, 2), None, None, None)),
    )
    request = OmniDiffusionRequest(
        request_id="0",
        # No `negative_prompt_ids`: this is the dataset shape that used to fail silently.
        prompt={"prompt_token_ids": [1, 2, 3]},
        sampling_params=OmniDiffusionSamplingParams(
            height=16,
            width=16,
            num_inference_steps=2,
            guidance_scale=4.0,
            output_type="latent",
            seed=0,
        ),
    )
    with (
        patch.object(rollout_module, "configure_boogu_sde_timesteps"),
        patch.object(rollout_module, "get_boogu_freqs_real", return_value=None),
        pytest.raises(ValueError, match="negative_prompt_ids"),
    ):
        pipeline.forward(request)

    # The guard fires before any denoise step, so no unguided sample is produced.
    pipeline.scheduler.step.assert_not_called()


@pytest.mark.parametrize("has_condition", [False, True])
@pytest.mark.parametrize("has_negative", [False, True])
def test_prepare_model_inputs_accepts_single_step_tensors(adapters, tmp_path, has_condition, has_negative):
    scheduler_dir = tmp_path / "scheduler"
    scheduler_dir.mkdir()
    (scheduler_dir / "scheduler_config.json").write_text('{"num_train_timesteps": 2000}', encoding="utf-8")
    config = _model_config(adapters)
    object.__setattr__(config, "local_path", str(tmp_path))
    module = SimpleNamespace(config=SimpleNamespace(axes_dim_rope=[16, 24, 24], axes_lens=[1, 8, 8]))
    latents = torch.arange(96, dtype=torch.float16).reshape(2, 3, 4, 4)
    timesteps = torch.tensor([500.0, 1500.0])
    micro_batch = TensorDict({}, batch_size=[2])
    tu.assign_non_tensor(micro_batch, num_train_timesteps=2000)
    if has_condition:
        micro_batch["condition_image_latents"] = latents.float() + 1
    kwargs = dict(
        module=module,
        model_config=config,
        prompt_embeds=torch.ones(2, 5, 8),
        prompt_embeds_mask=torch.ones(2, 5, dtype=torch.bool),
        negative_prompt_embeds=torch.zeros(2, 5, 8) if has_negative else None,
        negative_prompt_embeds_mask=torch.zeros(2, 5, dtype=torch.bool) if has_negative else None,
        micro_batch=micro_batch,
    )
    freqs_cis = torch.ones(1, dtype=torch.complex64)
    with (
        patch.object(adapters.nft, "get_boogu_freqs_cis", return_value=freqs_cis) as nft_freqs,
        patch.object(adapters.flow, "get_boogu_freqs_cis", return_value=freqs_cis),
    ):
        actual = adapters.adapter.prepare_model_inputs(latents=latents, timesteps=timesteps, step=7, **kwargs)
        expected = adapters.flow.BooguImage.prepare_model_inputs(
            latents=latents.unsqueeze(1), timesteps=timesteps.unsqueeze(1), step=0, **kwargs
        )

    nft_freqs.assert_called_once_with(module.config.axes_dim_rope, module.config.axes_lens)
    torch.testing.assert_close(actual, expected)
    model_inputs, negative_model_inputs = actual
    assert model_inputs["hidden_states"] is latents
    assert model_inputs["hidden_states"].shape == (2, 3, 4, 4)
    torch.testing.assert_close(model_inputs["timestep"], torch.tensor([0.75, 0.25], dtype=latents.dtype))
    assert (negative_model_inputs is not None) == has_negative
    if has_condition:
        references = model_inputs["ref_image_hidden_states"]
        assert len(references) == 2
        for index, images in enumerate(references):
            assert len(images) == 1
            torch.testing.assert_close(images[0], (latents.float() + 1)[index].to(latents.dtype))
    else:
        assert model_inputs["ref_image_hidden_states"] is None


def test_prepare_model_inputs_reads_the_engine_scale_not_the_checkpoint(adapters, tmp_path):
    """The engine's integer wins over whatever the checkpoint ships on disk.

    The adapter used to re-read ``num_train_timesteps`` from
    ``scheduler/scheduler_config.json``, so a checkpoint whose config disagreed with the
    engine's in-memory scheduler noised ``xt`` at one scale and conditioned the
    transformer on another.
    """
    scheduler_dir = tmp_path / "scheduler"
    scheduler_dir.mkdir()
    (scheduler_dir / "scheduler_config.json").write_text('{"num_train_timesteps": 1000}', encoding="utf-8")
    config = _model_config(adapters)
    object.__setattr__(config, "local_path", str(tmp_path))
    module = SimpleNamespace(config=SimpleNamespace(axes_dim_rope=[16, 24, 24], axes_lens=[1, 8, 8]))
    micro_batch = TensorDict({}, batch_size=[2])
    tu.assign_non_tensor(micro_batch, num_train_timesteps=2000)

    with patch.object(adapters.nft, "get_boogu_freqs_cis", return_value=torch.ones(1, dtype=torch.complex64)):
        model_inputs, _ = adapters.adapter.prepare_model_inputs(
            module=module,
            model_config=config,
            latents=torch.zeros(2, 3, 4, 4),
            timesteps=torch.tensor([500.0, 1500.0]),
            prompt_embeds=torch.ones(2, 5, 8),
            prompt_embeds_mask=torch.ones(2, 5, dtype=torch.bool),
            negative_prompt_embeds=None,
            negative_prompt_embeds_mask=None,
            micro_batch=micro_batch,
            step=0,
        )

    # 1 - 500/2000 and 1 - 1500/2000; the 1000 on disk would give 0.5 and -0.5.
    torch.testing.assert_close(model_inputs["timestep"], torch.tensor([0.75, 0.25]))


def test_prepare_model_inputs_requires_the_engine_scale(adapters):
    """A micro-batch without the engine's integer must fail loudly, not guess a scale."""
    with pytest.raises(ValueError, match="num_train_timesteps"):
        adapters.adapter.prepare_model_inputs(
            module=SimpleNamespace(),
            model_config=_model_config(adapters),
            latents=torch.zeros(2, 3, 4, 4),
            timesteps=torch.tensor([500.0, 1500.0]),
            prompt_embeds=torch.ones(2, 5, 8),
            prompt_embeds_mask=torch.ones(2, 5, dtype=torch.bool),
            negative_prompt_embeds=None,
            negative_prompt_embeds_mask=None,
            micro_batch=TensorDict({}, batch_size=[2]),
            step=0,
        )


@pytest.mark.parametrize("output_form", ["tuple", "sample", "tensor"])
def test_forward_inverts_velocity_and_reconstructs_x0(adapters, output_form):
    generator = torch.Generator().manual_seed(0)
    x0 = torch.randn(4, 3, 2, 2, generator=generator)
    epsilon = torch.randn(4, 3, 2, 2, generator=generator)
    t = torch.tensor([0.0, 0.25, 0.75, 1.0]).reshape(4, 1, 1, 1)
    xt = (1.0 - t) * x0 + t * epsilon
    velocity = x0 - epsilon
    outputs = {"tuple": (velocity,), "sample": SimpleNamespace(sample=velocity), "tensor": velocity}
    module = MagicMock(return_value=outputs[output_form])
    model_inputs = {"hidden_states": xt, "timestep": 1.0 - t.flatten(), "return_dict": False}

    prediction = adapters.adapter.forward(module, _model_config(adapters), model_inputs)

    module.assert_called_once_with(**model_inputs)
    torch.testing.assert_close(prediction, -velocity)
    torch.testing.assert_close(xt - t * prediction, x0, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(("guidance_scale", "expected_scale"), [(2.5, 2.5), (None, 4.0)])
def test_forward_applies_text_cfg_before_negation(adapters, guidance_scale, expected_scale):
    positive = torch.arange(24, dtype=torch.float32).reshape(2, 3, 2, 2)
    negative = positive.flip(-1) * 0.5
    module = MagicMock(side_effect=[(positive,), (negative,)])
    model_inputs = {"instruction_hidden_states": torch.ones(2, 5, 8)}
    negative_model_inputs = {"instruction_hidden_states": torch.zeros(2, 5, 8)}

    prediction = adapters.adapter.forward(
        module, _model_config(adapters, guidance_scale), model_inputs, negative_model_inputs
    )

    assert module.call_args_list == [call(**model_inputs), call(**negative_model_inputs)]
    expected = adapters.common.apply_boogu_text_cfg(positive, negative, expected_scale).neg()
    torch.testing.assert_close(prediction, expected)


@pytest.mark.parametrize(("guidance_scale", "has_negative"), [(0.5, True), (1.0, True)])
def test_forward_skips_cfg_without_active_guidance(adapters, guidance_scale, has_negative):
    velocity = torch.ones(2, 3, 2, 2)
    module = MagicMock(return_value=(velocity,))
    model_inputs = {"instruction_hidden_states": torch.ones(2, 5, 8)}
    negative_model_inputs = {"instruction_hidden_states": torch.zeros(2, 5, 8)} if has_negative else None

    prediction = adapters.adapter.forward(
        module, _model_config(adapters, guidance_scale), model_inputs, negative_model_inputs
    )

    module.assert_called_once_with(**model_inputs)
    torch.testing.assert_close(prediction, -velocity)


@pytest.mark.parametrize("guidance_scale", [4.0, None])
def test_forward_raises_when_cfg_active_without_negative_inputs(adapters, guidance_scale):
    """An active guidance scale with no negatives must fail loudly, not run unguided.

    Failure to do so trains against an unguided velocity while the config still claims
    guidance -- invisible, and the same silent-miss class as the LoRA-sync gap (#658).
    `None` resolves to Boogu's guided default (4.0), so it is the same regression.
    """
    velocity = torch.ones(2, 3, 2, 2)
    module = MagicMock(return_value=(velocity,))
    model_inputs = {"instruction_hidden_states": torch.ones(2, 5, 8)}

    with pytest.raises(ValueError, match="text CFG is active"):
        adapters.adapter.forward(module, _model_config(adapters, guidance_scale), model_inputs, None)

    # The positive pass is still computed before the guard fires, so the caller sees
    # exactly one model call rather than a half-applied CFG blend.
    module.assert_called_once_with(**model_inputs)
