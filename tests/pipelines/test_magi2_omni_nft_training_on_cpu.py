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

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from peft import LoraConfig
from tensordict import TensorDict
from verl.workers.config import FSDPEngineConfig

from tests.models.test_magi2_transformer_on_cpu import _small_architecture
from verl_omni.models.magi2.config import magi2_checkpoint_identity
from verl_omni.models.magi2.sequence import Magi2Geometry, flow_time_features, flow_times
from verl_omni.models.magi2.transformer import Magi2ForTraining
from verl_omni.pipelines.magi2_omni_nft import Magi2OmniNFT
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.trainer.diffusion.diffusion_algos import OmniNFTLoss
from verl_omni.workers.config.diffusion import DiffusionLossConfig, DiffusionPipelineConfig
from verl_omni.workers.engine.fsdp.diffusers_impl import NFTDiffusersFSDPEngine
from verl_omni.workers.engine.lora_adapter_mixin import apply_lora_dtype, set_lora_input_casting


def _model_config() -> SimpleNamespace:
    return SimpleNamespace(
        architecture="Magi2VideoPipeline",
        algorithm="omni_nft",
        external_lib=None,
        condition_row_fields=[],
        pipeline=DiffusionPipelineConfig(
            height=16,
            width=16,
            frame_rate=25,
            num_frames=2,
            num_inference_steps=16,
            video_flow_shift=7,
            guidance_scale=1,
        ),
    )


def _batch() -> TensorDict:
    return TensorDict(
        {
            "video_latents_clean": torch.zeros(1, 1, 48),
            "audio_latents_clean": torch.zeros(1, 4, 64),
            "video_forward_noise": torch.ones(1, 1, 48),
            "audio_forward_noise": torch.full((1, 4, 64), 2.0),
            "train_timesteps": torch.tensor([[8, 1]], dtype=torch.long),
            "prompt_embeds": torch.randn(1, 3, 5120).bfloat16(),
            "prompt_embeds_mask": torch.tensor([[True, False, True]]),
            "reward_prob": torch.tensor([[[0.95, 0.95], [0.95, 0.95]]]),
        },
        batch_size=(1,),
    )


def test_step_ids_replay_both_native_times_and_latent_shapes() -> None:
    config = _model_config()
    assert DiffusionModelBase.get_class(config) is Magi2OmniNFT
    assert Magi2Geometry.from_request(100, 512, 896, 25) == Magi2Geometry(26, 32, 56, 176)
    assert Magi2Geometry.from_request(250, 720, 1280, 25) == Magi2Geometry(63, 45, 80, 431)

    scheduler = Magi2OmniNFT.build_scheduler(config)
    all_steps = torch.arange(16, 0, -1)
    torch.testing.assert_close(scheduler.sigmas[:-1], flow_times(all_steps)[0])
    batch = _batch()
    latents, ids, context = Magi2OmniNFT.prepare_training_inputs(batch, 0, scheduler)
    torch.testing.assert_close(context["video"]["xt"], torch.full((1, 1, 48), 0.875))
    torch.testing.assert_close(context["audio"]["xt"], torch.full((1, 4, 64), 1.5))
    assert latents.shape == (1, 5, 64)
    assert latents[:, :1, 48:].count_nonzero().item() == 0

    packed, negative = Magi2OmniNFT.prepare_model_inputs(
        None, config, latents, ids, batch["prompt_embeds"], batch["prompt_embeds_mask"], None, None, batch, 0
    )
    assert negative is None
    assert packed["valid"] == 7
    torch.testing.assert_close(packed["text"], batch["prompt_embeds"][0, [0, 2]])
    torch.testing.assert_close(packed["modality"], torch.tensor([0, 1, 1, 1, 1, 2, 2]))
    raw_times = torch.tensor([0.875, 0.75, 0.75, 0.75, 0.75, 0, 0])
    torch.testing.assert_close(packed["time_features"], flow_time_features(raw_times))
    torch.testing.assert_close(packed["coords"][:, 0], torch.tensor([0, 1, 1, 1, 1, 2, 3], dtype=torch.float32))


def test_reject_wrong_step_and_fsdp_wrap() -> None:
    batch = _batch()
    batch["train_timesteps"][0, 0] = 0
    with pytest.raises(ValueError, match="IDs from 1 to 16"):
        Magi2OmniNFT.prepare_training_inputs(batch, 0, Magi2OmniNFT.build_scheduler(_model_config()))

    cfg = FSDPEngineConfig(strategy="fsdp2", wrap_policy={"transformer_layer_cls_to_wrap": ["WrongLayer"]})
    with pytest.raises(ValueError, match="wrap each Magi2TransformerLayer"):
        Magi2OmniNFT.validate_engine_config(cfg)


def test_geometry_requires_explicit_frame_bucket() -> None:
    with pytest.raises(ValueError, match="at least 2 frames"):
        Magi2Geometry.from_request(1, 512, 896, 25)


def test_checkpoint_identity_binds_revision_and_original_index(tmp_path: Path) -> None:
    index = tmp_path / "model.safetensors.index.json"
    contents = b'{"weight_map": {"weight": "model.safetensors"}}\n'
    index.write_bytes(contents)
    assert magi2_checkpoint_identity(index, required=False) is None
    with pytest.raises(ValueError, match="Expected one MAGI-2 base revision"):
        magi2_checkpoint_identity(index)
    revision = tmp_path / "revision.txt"
    revision.write_text("e" * 40 + "\n", encoding="utf-8")
    assert magi2_checkpoint_identity(index) == {
        "revision": "e" * 40,
        "index_sha256": sha256(contents).hexdigest(),
    }
    revision.write_text("main\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected one MAGI-2 base revision"):
        magi2_checkpoint_identity(index, required=False)


def test_one_omninft_engine_update_keeps_old_and_base_frozen() -> None:
    torch.manual_seed(1238)
    cfg = replace(_small_architecture(), video_channels=48, audio_channels=64, text_channels=5120)
    model = Magi2ForTraining(cfg)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" not in name:
                param.normal_(std=0.045)
    lora = LoraConfig(r=3, lora_alpha=6, target_modules=["attention.linear_qkv", "attention.linear_proj"])
    for name in ("default", "old"):
        model.add_adapter(lora, adapter_name=name)
    model.set_adapter("default")
    apply_lora_dtype(model, torch.float32)
    set_lora_input_casting(model, enabled=True)
    model.enable_gradient_checkpointing()
    engine = object.__new__(NFTDiffusersFSDPEngine)
    engine.model_config = _model_config()
    engine.module = model
    engine.use_ulysses_sp = False
    engine.scheduler = Magi2OmniNFT.build_scheduler(engine.model_config)
    engine.optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-2)

    seen = {}

    def omninft_loss(model_output, data, dp_group):
        seen.update(model_output)
        config = SimpleNamespace(
            diffusion_loss=DiffusionLossConfig(
                loss_mode="omni_nft", mix_beta=0.1, video_ref_kl_coef=2e-4, audio_ref_kl_coef=2e-4
            )
        )
        result = OmniNFTLoss()(config=config, model_output=model_output, data=data)
        return result.loss, result.metrics

    base_before = {name: param.detach().clone() for name, param in model.named_parameters() if not param.requires_grad}
    with patch.object(engine, "get_data_parallel_group", return_value=None):
        loss, _ = engine.forward_step(_batch(), omninft_loss, forward_only=False, step=0)
    assert set(OmniNFTLoss.required_model_output_keys) == set(seen)
    for media in ("video", "audio"):
        assert seen[f"{media}_forward_prediction"].requires_grad
        ref = seen[f"{media}_ref_forward_prediction"]
        assert not ref.requires_grad
        assert torch.equal(seen[f"{media}_forward_prediction"], ref)
        assert torch.equal(seen[f"{media}_old_prediction"], ref)
    assert loss.isfinite()
    loss.backward()
    engine.optimizer.step()
    params = dict(model.named_parameters())
    first = params["block.layers.0.attention.linear_qkv.lora_B.default.weight"]
    assert first.count_nonzero().item() > 0
    assert all(torch.equal(params[k], v) and params[k].grad is None for k, v in base_before.items())
