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
"""CPU unit tests for Cosmos3 checkpoint capability inspection and shared FlowGRPO math."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from verl_omni.pipelines.cosmos3_flow_grpo.capabilities import (
    inspect_cosmos3_checkpoint,
    resolve_cosmos3_task,
    resolve_cosmos3_tokenizer_dir,
    validate_cosmos3_task_and_media,
)
from verl_omni.pipelines.cosmos3_flow_grpo.common import (
    COSMOS3_I2V_DEFAULT_FLOW_SHIFT,
    COSMOS3_T2I_DEFAULT_FLOW_SHIFT,
    COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL,
    apply_cosmos3_metadata_templates,
    build_cosmos3_transformer_inputs,
    configure_cosmos3_scheduler,
    format_cosmos3_prompts,
    get_3d_mrope_ids_vae_tokens,
    is_cosmos3_cfg_active,
    map_cosmos3_lora_tensors,
    map_cosmos3_lora_update_to_engine,
    pad_token_ids_to_length,
    resolve_cosmos3_flow_shift,
    resolve_cosmos3_guidance_interval,
    snap_cosmos3_geometry,
    tokenize_cosmos3_prompt,
    unpad_token_ids,
    validate_cosmos3_lora_target_modules,
)
from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler


def _write_checkpoint_metadata(
    root: Path,
    *,
    pipeline_class: str = "Cosmos3OmniDiffusersPipeline",
    transformer_cfg: dict[str, Any] | None = None,
    scheduler_cfg: dict[str, Any] | None = None,
    with_tokenizer: bool = True,
    with_chat_template: bool = True,
    model_index_extra: dict[str, Any] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    model_index = {"_class_name": pipeline_class, **(model_index_extra or {})}
    (root / "model_index.json").write_text(json.dumps(model_index), encoding="utf-8")

    tf_dir = root / "transformer"
    tf_dir.mkdir(exist_ok=True)
    default_tf = {
        "num_hidden_layers": 36,
        "hidden_size": 4096,
        "hidden_act": "silu",
        "base_fps": 24,
        "action_gen": True,
        "sound_gen": True,
    }
    if transformer_cfg is not None:
        default_tf.update(transformer_cfg)
    (tf_dir / "config.json").write_text(json.dumps(default_tf), encoding="utf-8")

    sched_dir = root / "scheduler"
    sched_dir.mkdir(exist_ok=True)
    default_sched = {
        "_class_name": "UniPCMultistepScheduler",
        "use_karras_sigmas": True,
        "sigma_max": 200.0,
    }
    if scheduler_cfg is not None:
        default_sched.update(scheduler_cfg)
    (sched_dir / "scheduler_config.json").write_text(json.dumps(default_sched), encoding="utf-8")

    if with_tokenizer:
        tok_dir = root / "text_tokenizer"
        tok_dir.mkdir(exist_ok=True)
        (tok_dir / "tokenizer_config.json").write_text(json.dumps({}), encoding="utf-8")
        if with_chat_template:
            (tok_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    return root


class _FakeCosmos3Tokenizer:
    """Minimal deterministic tokenizer supporting Cosmos3 chat templates."""

    def __init__(self, *, chat_template: str | None = "jinja", name_or_path: str = "") -> None:
        self.chat_template = chat_template
        self.eos_token_id = 151645
        self.pad_token_id = 151643
        self.unk_token_id = 0
        self.name_or_path = name_or_path
        self._special = {"<|vision_start|>": 151652}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._special.get(token, self.unk_token_id)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._special)

    def apply_chat_template(
        self,
        conversations: list[dict[str, str]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        del tokenize, add_generation_prompt
        tokens: list[int] = [10]
        for msg in conversations:
            tokens.append(11 if msg["role"] == "system" else 12)
            for word in msg["content"].split():
                tokens.append(100 + (sum(ord(ch) for ch in word) % 900))
        return tokens


def test_capabilities_detect_all_five_bf16_variants_and_tiny_random(tmp_path: Path):
    edge_dir = _write_checkpoint_metadata(
        tmp_path / "edge",
        pipeline_class="Cosmos3OmniPipeline",
        transformer_cfg={
            "backbone_type": "cosmos3_edge_nemotron_dense",
            "hidden_act": "relu2",
            "num_hidden_layers": 28,
            "hidden_size": 2048,
            "action_gen": True,
            "sound_gen": False,
        },
        model_index_extra={"default_use_system_prompt": False},
    )
    edge = inspect_cosmos3_checkpoint(edge_dir)
    assert edge.variant == "edge"
    assert edge.supported_tasks == frozenset({"t2i", "i2v"})
    assert edge.is_tiny_random is False
    assert edge.default_use_system_prompt is False

    nano = inspect_cosmos3_checkpoint(_write_checkpoint_metadata(tmp_path / "nano"))
    assert nano.variant == "nano"
    assert nano.supported_tasks == frozenset({"t2i", "i2v"})

    super_t2i = inspect_cosmos3_checkpoint(
        _write_checkpoint_metadata(
            tmp_path / "super_t2i",
            transformer_cfg={"num_hidden_layers": 64, "hidden_size": 5120, "action_gen": False, "sound_gen": True},
        )
    )
    assert super_t2i.variant == "super_t2i"
    assert super_t2i.supported_tasks == frozenset({"t2i"})
    assert super_t2i.default_use_resolution_template is False

    super_all = inspect_cosmos3_checkpoint(
        _write_checkpoint_metadata(
            tmp_path / "super",
            transformer_cfg={"num_hidden_layers": 64, "hidden_size": 5120, "action_gen": True, "sound_gen": True},
        )
    )
    assert super_all.variant == "super"
    assert super_all.supported_tasks == frozenset({"t2i", "i2v"})

    super_i2v = inspect_cosmos3_checkpoint(
        _write_checkpoint_metadata(
            tmp_path / "super_i2v",
            transformer_cfg={
                "num_hidden_layers": 64,
                "hidden_size": 5120,
                "action_gen": False,
                "sound_gen": False,
                "base_fps": 16,
            },
        )
    )
    assert super_i2v.variant == "super_i2v"
    assert super_i2v.supported_tasks == frozenset({"i2v"})
    assert super_i2v.base_fps == 16.0

    tiny_edge = inspect_cosmos3_checkpoint(
        _write_checkpoint_metadata(
            tmp_path / "tiny_edge",
            pipeline_class="Cosmos3OmniPipeline",
            transformer_cfg={
                "backbone_type": "cosmos3_edge_nemotron_dense",
                "hidden_act": "relu2",
                "num_hidden_layers": 2,
                "hidden_size": 64,
            },
        )
    )
    assert tiny_edge.variant == "tiny_edge"
    assert tiny_edge.is_tiny_random is True
    assert tiny_edge.supported_tasks == frozenset({"t2i", "i2v"})


def test_capabilities_reject_fp8_distilled_and_task_media_conflicts(tmp_path: Path):
    fp8_dir = _write_checkpoint_metadata(
        tmp_path / "fp8",
        transformer_cfg={"quantization_config": {"quant_method": "modelopt_fp8"}},
    )
    with pytest.raises(ValueError, match="FP8"):
        inspect_cosmos3_checkpoint(fp8_dir)

    distilled_dir = _write_checkpoint_metadata(
        tmp_path / "four_step",
        scheduler_cfg={
            "_class_name": "FlowMatchEulerDiscreteScheduler",
            "fixed_step_sampler_config": {"sample_type": "sde", "t_list": [1.0, 0.9375, 0.8333, 0.625]},
        },
    )
    with pytest.raises(ValueError, match="4Step"):
        inspect_cosmos3_checkpoint(distilled_dir)

    super_t2i = inspect_cosmos3_checkpoint(
        _write_checkpoint_metadata(
            tmp_path / "super_t2i_chk",
            transformer_cfg={"num_hidden_layers": 64, "hidden_size": 5120, "action_gen": False, "sound_gen": True},
        )
    )
    with pytest.raises(ValueError, match="super_t2i"):
        validate_cosmos3_task_and_media(super_t2i, "i2v", num_images=1)

    super_i2v = inspect_cosmos3_checkpoint(
        _write_checkpoint_metadata(
            tmp_path / "super_i2v_chk",
            transformer_cfg={
                "num_hidden_layers": 64,
                "hidden_size": 5120,
                "action_gen": False,
                "sound_gen": False,
                "base_fps": 16,
            },
        )
    )
    with pytest.raises(ValueError, match="super_i2v"):
        validate_cosmos3_task_and_media(super_i2v, "t2i", num_images=0)
    with pytest.raises(ValueError, match="requires exactly 1 reference image"):
        validate_cosmos3_task_and_media(super_i2v, "i2v", num_images=0)

    with pytest.raises(ValueError, match="non-negative"):
        validate_cosmos3_task_and_media(None, "t2i", num_images=-1)
    with pytest.raises(ValueError, match="T2I does not accept reference images"):
        validate_cosmos3_task_and_media(None, "t2i", num_images=1)
    with pytest.raises(ValueError, match="requires exactly 1 reference image"):
        validate_cosmos3_task_and_media(None, "i2v", num_images=2)
    with pytest.raises(ValueError, match="reference video or audio"):
        validate_cosmos3_task_and_media(None, "i2v", num_images=1, has_video=True)
    with pytest.raises(ValueError, match="Unsupported Cosmos3 FlowGRPO task"):
        resolve_cosmos3_task("t2v")


def test_resolve_tokenizer_dir_requires_text_tokenizer_and_chat_template(tmp_path: Path):
    good = _write_checkpoint_metadata(tmp_path / "good")
    assert resolve_cosmos3_tokenizer_dir(good) == good / "text_tokenizer"

    missing_tok = _write_checkpoint_metadata(tmp_path / "no_tok", with_tokenizer=False)
    with pytest.raises(FileNotFoundError, match="text_tokenizer"):
        resolve_cosmos3_tokenizer_dir(missing_tok)

    missing_tmpl = _write_checkpoint_metadata(tmp_path / "no_tmpl", with_chat_template=False)
    with pytest.raises(ValueError, match="chat template"):
        resolve_cosmos3_tokenizer_dir(missing_tmpl)


def test_geometry_snapping_32px_and_4k_plus_1():
    assert snap_cosmos3_geometry(640, 640, 1, task="t2i") == (640, 640, 1)
    assert snap_cosmos3_geometry(500, 720, 12, task="t2i") == (512, 736, 1)
    assert snap_cosmos3_geometry(480, 832, 6, task="i2v") == (480, 832, 9)
    assert snap_cosmos3_geometry(480, 832, 25, task="i2v") == (480, 832, 25)
    with pytest.raises(ValueError, match="num_frames >= 5"):
        snap_cosmos3_geometry(480, 832, 1, task="i2v")


def test_format_and_tokenize_prompt_validates_chat_template_and_preserves_framing():
    pos_fmt, neg_fmt = format_cosmos3_prompts(
        "A rolling ball",
        "blurry",
        task="i2v",
        height=64,
        width=96,
        num_frames=9,
        frame_rate=24.0,
        use_duration_template=True,
        use_resolution_template=True,
    )
    assert "64x96" in pos_fmt and "0.4 seconds" in pos_fmt
    assert "not of 64x96" in neg_fmt and "not 0.4 seconds" in neg_fmt

    tok_no_tmpl = _FakeCosmos3Tokenizer(chat_template=None)
    with pytest.raises(ValueError, match="chat_template"):
        tokenize_cosmos3_prompt(tok_no_tmpl, "a red ball", max_sequence_length=16)

    tok = _FakeCosmos3Tokenizer()
    long_text = " ".join(f"word{i}" for i in range(40))
    ids = tokenize_cosmos3_prompt(tok, long_text, max_sequence_length=12)
    assert len(ids) == 12
    assert ids[-2:] == [tok.eos_token_id, tok.convert_tokens_to_ids("<|vision_start|>")]


def test_padded_token_ids_survive_collation_and_permutation():
    seq_a = [10, 12, 101, 102, 151645, 151652]
    seq_b = [10, 12, 205, 151645, 151652]
    pad_a, mask_a = pad_token_ids_to_length(seq_a, max_length=16, pad_token_id=0)
    pad_b, mask_b = pad_token_ids_to_length(seq_b, max_length=16, pad_token_id=0)

    batch_ids = torch.cat([pad_a, pad_b], dim=0)
    batch_masks = torch.cat([mask_a, mask_b], dim=0)
    perm = torch.tensor([1, 0], dtype=torch.long)
    shuffled_ids = batch_ids[perm]
    shuffled_masks = batch_masks[perm]

    assert unpad_token_ids(shuffled_ids[0], shuffled_masks[0]).tolist() == seq_b
    assert unpad_token_ids(shuffled_ids[1], shuffled_masks[1]).tolist() == seq_a


def test_flow_schedule_starts_at_one_and_is_stable_on_step_zero():
    for steps, shift, sde_type in ((8, 3.0, "sde"), (10, 12.0, "cps"), (10, 12.0, "dance_sde")):
        scheduler = FlowMatchSDEDiscreteScheduler()
        sigmas, timesteps = configure_cosmos3_scheduler(scheduler, steps, shift, device="cpu")
        assert sigmas.shape == (steps + 1,)
        assert timesteps.shape == (steps,)
        assert float(sigmas[0]) == 1.0
        assert float(sigmas[-1]) == 0.0
        assert torch.allclose(timesteps, sigmas[:-1] * 1000.0)

        sample = torch.randn(1, 4, 1, 2, 2, dtype=torch.float32)
        velocity = torch.randn_like(sample)
        gen = torch.Generator(device="cpu").manual_seed(7)
        prev, log_prob, mean, std_dev_t = scheduler.sample_previous_step(
            sample=sample,
            model_output=velocity,
            timestep=timesteps[0:1],
            generator=gen,
            noise_level=0.8,
            sde_type=sde_type,
            return_logprobs=True,
        )
        assert torch.isfinite(prev).all()
        assert torch.isfinite(log_prob).all()
        assert torch.isfinite(mean).all()
        assert torch.isfinite(std_dev_t).all()


def test_cfg_window_boundaries_and_base_fps_mrope_scaling():
    assert is_cosmos3_cfg_active(399.9, 5.0, COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL) is False
    assert is_cosmos3_cfg_active(400.0, 5.0, COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL) is True
    assert is_cosmos3_cfg_active(1000.0, 5.0, COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL) is True
    assert is_cosmos3_cfg_active(1000.1, 5.0, COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL) is False
    assert is_cosmos3_cfg_active(100.0, 6.0, None) is True
    assert is_cosmos3_cfg_active(500.0, 1.0, COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL) is False

    ids_24, _ = get_3d_mrope_ids_vae_tokens(grid_t=3, grid_h=2, grid_w=2, temporal_offset=100, fps=24.0, base_fps=24.0)
    ids_16, _ = get_3d_mrope_ids_vae_tokens(grid_t=3, grid_h=2, grid_w=2, temporal_offset=100, fps=24.0, base_fps=16.0)
    # Frame 1 temporal position advances by base_fps / fps.
    assert math.isclose(float(ids_24[0, 4]) - 100.0, 1.0, rel_tol=1e-5)
    assert math.isclose(float(ids_16[0, 4]) - 100.0, 16.0 / 24.0, rel_tol=1e-5)


def test_lora_allowlist_and_regex_remapping():
    assert validate_cosmos3_lora_target_modules(["add_q_proj", "to_add_out"]) == ["add_q_proj", "to_add_out"]

    for bad in ("all-linear", "add_q_proj", "mlp_moe_gen.gate_proj", ["to_q"], ["gate_proj"], ["lm_head"], []):
        with pytest.raises(ValueError):
            validate_cosmos3_lora_target_modules(bad)

    diffusers_tensors = {
        "transformer.base_model.model.layers.0.self_attn.add_q_proj.lora_A.weight": torch.randn(4, 16),
        "transformer.base_model.model.layers.0.self_attn.add_q_proj.lora_B.weight": torch.randn(16, 4),
        "transformer.layers.3.self_attn.to_add_out.lora_A.weight": torch.randn(4, 16),
    }
    mapped, new_peft = map_cosmos3_lora_update_to_engine(
        diffusers_tensors,
        {"r": 4, "lora_alpha": 8, "target_modules": ["add_q_proj", "to_add_out"]},
    )
    assert set(mapped.keys()) == {
        "transformer.gen_layers.0.cross_attention.to_q.lora_A.weight",
        "transformer.gen_layers.0.cross_attention.to_q.lora_B.weight",
        "transformer.gen_layers.3.cross_attention.to_out.lora_A.weight",
    }
    assert new_peft["target_modules"] == [r"cross_attention\.to_q", r"cross_attention\.to_out"]

    # Confirm regex targets match gen_layers and NEVER match frozen understanding self_attn.
    gen_name = "transformer.gen_layers.0.cross_attention.to_q"
    und_name = "transformer.language_model.layers.0.self_attn.to_q"
    assert any(re.match(rf".*\.{pat}$", gen_name) for pat in new_peft["target_modules"])
    assert not any(re.match(rf".*\.{pat}$", und_name) for pat in new_peft["target_modules"])

    with pytest.raises(ValueError, match="unsupported tensor key"):
        map_cosmos3_lora_tensors({"transformer.layers.0.self_attn.to_q.lora_A.weight": torch.randn(4, 16)})


def test_lora_mlp_moe_gen_allowlist_and_remapping():
    targets = [
        "add_q_proj",
        "add_k_proj",
        "add_v_proj",
        "to_add_out",
        "mlp_moe_gen.gate_proj",
        "mlp_moe_gen.up_proj",
        "mlp_moe_gen.down_proj",
    ]
    assert validate_cosmos3_lora_target_modules(targets) == targets

    for bad in (
        ["up_proj"],
        ["down_proj"],
        ["mlp.gate_proj"],
        ["mlp.up_proj"],
        ["mlp.down_proj"],
        ["layers.0.mlp.gate_proj"],
    ):
        with pytest.raises(ValueError):
            validate_cosmos3_lora_target_modules(bad)

    diffusers_tensors = {
        "transformer.base_model.model.layers.0.self_attn.add_q_proj.lora_A.weight": torch.randn(4, 16),
        "transformer.base_model.model.layers.12.mlp_moe_gen.gate_proj.lora_A.weight": torch.randn(4, 16),
        "transformer.base_model.model.layers.12.mlp_moe_gen.gate_proj.lora_B.weight": torch.randn(16, 4),
        "transformer.layers.35.mlp_moe_gen.up_proj.lora_A.weight": torch.randn(4, 16),
        "transformer.layers.35.mlp_moe_gen.down_proj.lora_B.weight": torch.randn(16, 4),
    }
    mapped, new_peft = map_cosmos3_lora_update_to_engine(
        diffusers_tensors,
        {
            "r": 4,
            "lora_alpha": 8,
            "target_modules": [
                "add_q_proj",
                "mlp_moe_gen.gate_proj",
                "mlp_moe_gen.up_proj",
                "mlp_moe_gen.down_proj",
            ],
        },
    )
    assert set(mapped.keys()) == {
        "transformer.gen_layers.0.cross_attention.to_q.lora_A.weight",
        "transformer.gen_layers.12.mlp.gate_proj.lora_A.weight",
        "transformer.gen_layers.12.mlp.gate_proj.lora_B.weight",
        "transformer.gen_layers.35.mlp.up_proj.lora_A.weight",
        "transformer.gen_layers.35.mlp.down_proj.lora_B.weight",
    }
    assert new_peft["target_modules"] == [
        r"cross_attention\.to_q",
        r"gen_layers\.\d+\.mlp\.gate_proj",
        r"gen_layers\.\d+\.mlp\.up_proj",
        r"gen_layers\.\d+\.mlp\.down_proj",
    ]

    # Confirm generation MLP regexes match gen_layers and NEVER match frozen understanding MLP.
    gen_mlp_name = "transformer.gen_layers.12.mlp.gate_proj"
    und_mlp_name = "transformer.language_model.model.layers.12.mlp.gate_proj"
    bare_mlp_name = "transformer.layers.12.mlp.gate_proj"
    assert any(re.search(rf"(?:^|\.){pat}$", gen_mlp_name) for pat in new_peft["target_modules"])
    assert not any(re.search(rf"(?:^|\.){pat}$", und_mlp_name) for pat in new_peft["target_modules"])
    assert not any(re.search(rf"(?:^|\.){pat}$", bare_mlp_name) for pat in new_peft["target_modules"])

    with pytest.raises(ValueError, match="unsupported tensor key"):
        map_cosmos3_lora_tensors({"transformer.layers.0.mlp.gate_proj.lora_A.weight": torch.randn(4, 16)})

    _, inferred_peft = map_cosmos3_lora_update_to_engine(diffusers_tensors, None)
    assert inferred_peft["target_modules"] == [
        r"cross_attention\.to_q",
        r"cross_attention\.to_k",
        r"cross_attention\.to_v",
        r"cross_attention\.to_out",
        r"gen_layers\.\d+\.mlp\.gate_proj",
        r"gen_layers\.\d+\.mlp\.up_proj",
        r"gen_layers\.\d+\.mlp\.down_proj",
    ]


def test_build_transformer_inputs_shapes_for_t2i_and_i2v():
    cfg = SimpleNamespace(
        latent_patch_size=2,
        enable_fps_modulation=True,
        unified_3d_mrope_reset_spatial_ids=True,
        unified_3d_mrope_temporal_modality_margin=15000,
        base_fps=24,
    )
    ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    t2i_lat = torch.zeros(1, 48, 1, 4, 4)
    t2i = build_cosmos3_transformer_inputs(
        input_ids=ids,
        vision_latent=t2i_lat,
        timestep=torch.tensor(500.0),
        transformer_config=cfg,
        is_i2v=False,
        fps=24.0,
    )
    assert t2i["und_len"] == 4
    assert t2i["sequence_length"] == 4 + 4
    assert t2i["vision_mse_loss_indexes"].tolist() == [4, 5, 6, 7]

    i2v_lat = torch.zeros(1, 48, 3, 4, 4)
    i2v = build_cosmos3_transformer_inputs(
        input_ids=ids,
        vision_latent=i2v_lat,
        timestep=torch.tensor(500.0),
        transformer_config=cfg,
        is_i2v=True,
        fps=24.0,
    )
    assert i2v["sequence_length"] == 4 + 12
    assert i2v["vision_noisy_frame_indexes"][0].tolist() == [1, 2]
    assert i2v["vision_mse_loss_indexes"].tolist() == list(range(8, 16))
    assert i2v["vision_timesteps"].shape == (8,)


def test_capabilities_reject_non_positive_dims_invalid_base_fps_and_blank_templates(tmp_path: Path):
    for bad_dims in (
        {"num_hidden_layers": 0, "hidden_size": 4096},
        {"num_hidden_layers": -2, "hidden_size": 4096},
        {"num_hidden_layers": 36, "hidden_size": 0},
        {"num_hidden_layers": 36, "hidden_size": -64},
    ):
        bad_dir = _write_checkpoint_metadata(
            tmp_path / f"dims_{bad_dims['num_hidden_layers']}_{bad_dims['hidden_size']}",
            transformer_cfg=bad_dims,
        )
        with pytest.raises(ValueError, match="must be positive"):
            inspect_cosmos3_checkpoint(bad_dir)

    for idx, bad_fps in enumerate((0, -24.0, float("nan"), float("inf"))):
        bad_dir = _write_checkpoint_metadata(
            tmp_path / f"fps_{idx}",
            transformer_cfg={"base_fps": bad_fps},
        )
        with pytest.raises(ValueError, match="base_fps must be finite and positive"):
            inspect_cosmos3_checkpoint(bad_dir)

    blank_jinja = _write_checkpoint_metadata(tmp_path / "blank_jinja", with_chat_template=False)
    (blank_jinja / "text_tokenizer" / "chat_template.jinja").write_text("   \n\t  ", encoding="utf-8")
    with pytest.raises(ValueError, match="chat template"):
        resolve_cosmos3_tokenizer_dir(blank_jinja)

    blank_cfg_tmpl = _write_checkpoint_metadata(tmp_path / "blank_cfg_tmpl", with_chat_template=False)
    (blank_cfg_tmpl / "text_tokenizer" / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "   "}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="chat template"):
        resolve_cosmos3_tokenizer_dir(blank_cfg_tmpl)

    non_str_cfg_tmpl = _write_checkpoint_metadata(tmp_path / "non_str_cfg_tmpl", with_chat_template=False)
    (non_str_cfg_tmpl / "text_tokenizer" / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": ["{{ messages }}"]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="chat template"):
        resolve_cosmos3_tokenizer_dir(non_str_cfg_tmpl)

    valid_cfg_tmpl = _write_checkpoint_metadata(tmp_path / "valid_cfg_tmpl", with_chat_template=False)
    (valid_cfg_tmpl / "text_tokenizer" / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{{ messages }}"}), encoding="utf-8"
    )
    assert resolve_cosmos3_tokenizer_dir(valid_cfg_tmpl) == valid_cfg_tmpl / "text_tokenizer"

    blank_jinja_with_cfg = _write_checkpoint_metadata(tmp_path / "blank_jinja_with_cfg", with_chat_template=False)
    (blank_jinja_with_cfg / "text_tokenizer" / "chat_template.jinja").write_text("  \n\t ", encoding="utf-8")
    (blank_jinja_with_cfg / "text_tokenizer" / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{{ messages }}"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"chat_template\.jinja.*blank"):
        resolve_cosmos3_tokenizer_dir(blank_jinja_with_cfg)


def test_flow_shift_guidance_interval_metadata_and_mrope_validation():
    assert resolve_cosmos3_flow_shift({}, task="t2i") == COSMOS3_T2I_DEFAULT_FLOW_SHIFT
    assert resolve_cosmos3_flow_shift({}, task="i2v") == COSMOS3_I2V_DEFAULT_FLOW_SHIFT
    assert resolve_cosmos3_flow_shift({"flow_shift": 4.5, "video_flow_shift": 12.0}, task="t2i") == 4.5
    assert resolve_cosmos3_flow_shift({"flow_shift": 8.0, "video_flow_shift": 12.0}, task="i2v") == 8.0
    assert resolve_cosmos3_flow_shift({"video_flow_shift": 3.0}, task="t2i") == 3.0
    assert resolve_cosmos3_flow_shift(SimpleNamespace(video_flow_shift=12.0), task="i2v") == 12.0

    for bad_shift in (0.0, -3.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="must be finite and positive"):
            resolve_cosmos3_flow_shift({"flow_shift": bad_shift}, task="t2i")
        with pytest.raises(ValueError, match="must be finite and positive"):
            resolve_cosmos3_flow_shift({"video_flow_shift": bad_shift}, task="i2v")

    assert resolve_cosmos3_guidance_interval("t2i", None, explicitly_set=False) == COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL
    assert resolve_cosmos3_guidance_interval("t2i", None, explicitly_set=True) is None
    assert resolve_cosmos3_guidance_interval("i2v", None, explicitly_set=False) is None
    assert resolve_cosmos3_guidance_interval("t2i", [200.0, 900.0]) == (200.0, 900.0)
    for bad_interval in (
        [float("nan"), 1000.0],
        [400.0, float("nan")],
        [float("-inf"), 1000.0],
        [400.0, float("inf")],
        [800.0, 400.0],
    ):
        with pytest.raises(ValueError, match="guidance_interval"):
            resolve_cosmos3_guidance_interval("t2i", bad_interval)

    for bad_fps in (0.0, -24.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="frame_rate must be finite and positive"):
            apply_cosmos3_metadata_templates("A rolling ball", 9, bad_fps, 64, 64)
        with pytest.raises(ValueError, match="fps must be finite and positive"):
            get_3d_mrope_ids_vae_tokens(grid_t=3, grid_h=2, grid_w=2, temporal_offset=10, fps=bad_fps, base_fps=24.0)
        with pytest.raises(ValueError, match="base_fps must be finite and positive"):
            get_3d_mrope_ids_vae_tokens(grid_t=3, grid_h=2, grid_w=2, temporal_offset=10, fps=24.0, base_fps=bad_fps)

    with pytest.raises(ValueError, match="temporal_compression_factor must be positive"):
        get_3d_mrope_ids_vae_tokens(
            grid_t=3, grid_h=2, grid_w=2, temporal_offset=10, fps=24.0, base_fps=24.0, temporal_compression_factor=0
        )
