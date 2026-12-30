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
"""CPU and 2-rank Gloo FSDP2 tests for MAGI-2 offline unprojected DMD2 distillation."""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import sys
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from hydra import compose, initialize_config_dir
from safetensors import safe_open
from safetensors.torch import save_file
from tensordict import TensorDict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.config import CheckpointConfig, FSDPEngineConfig, FSDPOptimizerConfig
from verl.workers.engine.fsdp.utils.checkpoint_manager import FSDPCheckpointManager

import verl_omni
import verl_omni.pipelines  # noqa: F401
from verl_omni.models.magi2.config import Magi2Architecture, Magi2Experts, magi2_rope_bands
from verl_omni.models.magi2.transformer import Magi2ForTraining
from verl_omni.pipelines.magi2_dmd2 import (
    MAGI2_DEFAULT_LORA_TARGET_MODULES,
    MAGI2_VLLM_LORA_PREFIX,
    Magi2DMD2,
    Magi2EulerSchedule,
    Magi2GenerationConfig,
    Magi2PromptCacheDataset,
    Magi2Sequence,
    export_magi2_fsdp_lora_for_vllm,
    magi2_prompt_cache_collate_fn,
    resolve_clip_geometry,
    sample_score_timesteps,
    shifted_schedule,
)
from verl_omni.pipelines.magi2_dmd2.actor_update import _apply_video_cfg, _select_backward_step
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.trainer.diffusion.distillation.utils import standard_cfg
from verl_omni.utils.config import validate_config
from verl_omni.utils.dataset.magi2_prompt_cache import EncodedPrompt, PromptEncoderSpec
from verl_omni.workers.config import DiffusionActorConfig, DiffusionLossConfig
from verl_omni.workers.engine.fsdp.diffusers_impl import PPODiffusersFSDPEngine
from verl_omni.workers.utils.losses import diffusion_loss

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_DIR = REPO_ROOT / "examples" / "dmd_trainer" / "magi2"


def _load_example_module(filename: str):
    path = EXAMPLE_DIR / filename
    mod_name = f"magi2_example_{path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _tiny_arch() -> Magi2Architecture:
    return Magi2Architecture(
        layers=2,
        hidden=16,
        head_dim=8,
        query_heads=2,
        kv_heads=1,
        streams=2,
        video_channels=4,
        audio_channels=6,
        text_channels=8,
        dense_intermediate=16,
        modality_layers=(0,),
        expert_layers=(1,),
        experts=Magi2Experts(
            heads=2,
            count=4,
            top_k=2,
            scale=1.0,
            width=16,
            intermediate=8,
            shared_intermediate=8,
            modality_intermediate=8,
        ),
    )


def _init_tiny_magi2_model(arch: Magi2Architecture, *, seed: int = 123) -> Magi2ForTraining:
    torch.manual_seed(seed)
    model = Magi2ForTraining(arch)
    # Magi2ForTraining allocates MoE expert weights via torch.empty for meta/sharded checkpoint loading.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "W_gate_up" in name or "W_down" in name:
                param.normal_(0.0, 0.02)
            elif not bool(torch.isfinite(param).all().item()):
                param.normal_(0.0, 0.02)
    return model


def _write_tiny_magi2_checkpoint(directory: Path, arch: Magi2Architecture) -> tuple[Path, dict[str, torch.Tensor]]:
    model = _init_tiny_magi2_model(arch, seed=123)
    state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
    keys = sorted(state.keys())
    half = max(1, len(keys) // 2)
    shards = [
        ("model-00001-of-00002.safetensors", keys[:half]),
        ("model-00002-of-00002.safetensors", keys[half:]),
    ]
    weight_map: dict[str, str] = {}
    for shard_name, shard_keys in shards:
        if not shard_keys:
            continue
        save_file({k: state[k] for k in shard_keys}, directory / shard_name)
        weight_map.update(dict.fromkeys(shard_keys, shard_name))
    index_path = directory / "model.safetensors.index.json"
    index_path.write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    (directory / "config.json").write_text(json.dumps({"arch_config": model.config.arch_config}), encoding="utf-8")
    return index_path, state


class _TinyFakeEncoder:
    """Deterministic CPU stub matching Magi2PromptEncoderProtocol."""

    def __init__(self, hidden_size: int = 8) -> None:
        self.hidden_size = hidden_size

    def encode_with_inputs(self, prompt: str, groups: list[dict] | None = None) -> EncodedPrompt:
        tok_len = max(2, len(prompt.split()))
        base = float((sum(ord(c) for c in prompt) % 19) + 1) / 10.0
        embeds = torch.full((tok_len, self.hidden_size), base, dtype=torch.bfloat16)
        input_ids = torch.arange(1, tok_len + 1, dtype=torch.int64)
        attention_mask = torch.ones((tok_len,), dtype=torch.int64)
        return EncodedPrompt(
            prompt_embeds=embeds,
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_start=0,
            prompt_embeds_mask=torch.ones((tok_len,), dtype=torch.bool),
        )


class TestMagi2DMD2Units:
    def test_adapter_registration_and_lora_validation(self):
        assert DiffusionModelBase.get_class_by_name("Magi2ForTraining", "dmd2") is Magi2DMD2

        good_cfg = SimpleNamespace(
            lora_rank=32,
            lora={},
            target_modules=list(MAGI2_DEFAULT_LORA_TARGET_MODULES),
            pipeline=SimpleNamespace(num_inference_steps=4),
        )
        Magi2DMD2.validate_lora_config(good_cfg)
        scheduler = Magi2DMD2.build_scheduler(good_cfg)
        Magi2DMD2.set_timesteps(scheduler, good_cfg, device="cpu")
        assert scheduler.schedule is not None
        assert scheduler.schedule.video_ts.shape == (5,)

        with pytest.raises(ValueError, match="lora_rank > 0"):
            Magi2DMD2.validate_lora_config(SimpleNamespace(lora_rank=0, lora={}, target_modules=None))
        with pytest.raises(ValueError, match="lora_dropout=0"):
            Magi2DMD2.validate_lora_config(
                SimpleNamespace(lora_rank=8, lora={"lora_dropout": 0.1}, target_modules=None)
            )
        with pytest.raises(ValueError, match="routed MoE"):
            Magi2DMD2.validate_lora_config(
                SimpleNamespace(lora_rank=8, lora={}, target_modules=["attention.linear_qkv", "mlp.split_linear"])
            )

    def test_dual_shift_schedule_and_teacher_grid_support(self):
        v_grid = shifted_schedule(16, 7.0)
        a_grid = shifted_schedule(16, 3.0)
        assert v_grid[0].item() == pytest.approx(1.0)
        assert v_grid[-1].item() == pytest.approx(0.0)
        assert v_grid[15].item() == pytest.approx(7.0 / 22.0)
        assert a_grid[15].item() == pytest.approx(1.0 / 6.0)

        gen = torch.Generator("cpu").manual_seed(0)
        t_v, t_a = sample_score_timesteps(64, mode="teacher_grid", teacher_steps=16, generator=gen)
        assert torch.all(t_v >= v_grid[15] - 1e-6) and torch.all(t_v <= v_grid[1] + 1e-6)
        assert torch.all(t_a >= a_grid[15] - 1e-6) and torch.all(t_a <= a_grid[1] + 1e-6)

        schedule = Magi2EulerSchedule.create(steps=4, video_shift=7.0, audio_shift=3.0)
        assert torch.all(schedule.video_delta > 0) and torch.all(schedule.audio_delta > 0)

    def test_video_cfg_normalizes_channel_axis_and_k_idx_is_deterministic(self):
        torch.manual_seed(0)
        cond = torch.randn(4, 2, 3, 5)
        uncond = torch.randn(4, 2, 3, 5)
        guided = _apply_video_cfg(cond, uncond, guidance_scale=3.0, cfg_norm="layer_norm")
        expected = standard_cfg(
            cond.permute(1, 2, 3, 0),
            uncond.permute(1, 2, 3, 0),
            3.0,
            cfg_norm="layer_norm",
        ).permute(3, 0, 1, 2)
        torch.testing.assert_close(guided, expected)
        # Channel-axis L2 norm must match cond at every (t, h, w) token.
        torch.testing.assert_close(guided.norm(dim=0), cond.norm(dim=0))

        assert _select_backward_step("fixed_last", 4, 123) == 3
        assert _select_backward_step("uniform", 4, 999) == _select_backward_step("uniform", 4, 999)

    def test_sequence_packing_propagates_gradients_to_video_and_audio(self):
        arch = _tiny_arch()
        model = _init_tiny_magi2_model(arch, seed=7)
        gen_cfg = Magi2GenerationConfig(
            video_latent_channels=arch.video_channels,
            audio_latent_channels=arch.audio_channels,
            time_channel_dim=16,
        )
        grid, audio_len = resolve_clip_geometry(width=32, height=32, seconds=0.04, gen_config=gen_cfg)
        text = torch.randn(3, arch.text_channels)
        seq = Magi2Sequence(gen_cfg, grid=grid, audio_len=audio_len, text=text)

        vid = torch.randn(arch.video_channels, *grid, requires_grad=True)
        aud = torch.randn(audio_len, arch.audio_channels, requires_grad=True)
        v_v, v_a = seq.forward(model, vid, 0.7, aud, 0.5)
        assert v_v.shape == vid.shape and v_a.shape == aud.shape
        (v_v.square().mean() + v_a.square().mean()).backward()
        assert vid.grad is not None and torch.isfinite(vid.grad).all()
        assert aud.grad is not None and torch.isfinite(aud.grad).all()

    def test_combo1_prompt_prep_and_prompt_cache_dataset_roundtrip(self, tmp_path: Path):
        prep_mod = _load_example_module("prepare_combo1_prompts.py")
        cache_mod = _load_example_module("build_prompt_cache.py")

        val_src = tmp_path / "compass.jsonl"
        train_src = tmp_path / "smd.jsonl"
        val_src.write_text(
            "\n".join(
                [
                    json.dumps({"prompt": "A thunderstorm rolls over pine trees with crisp thunder."}),
                    json.dumps({"prompt": "A street violinist plays under warm evening lamps."}),
                    json.dumps({"prompt": "A wooden sailboat glides over calm harbor water."}),
                    json.dumps({"prompt": "Raindrops tap steadily on a glass greenhouse roof."}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        # Include an exact case/whitespace duplicate of a validation prompt to assert zero leakage.
        train_src.write_text(
            "\n".join(
                [
                    json.dumps({"prompt": "  a thunderstorm rolls   over pine trees with crisp thunder. "}),
                    json.dumps({"prompt": "Waves crash rhythmically against basalt cliffs at dawn."}),
                    json.dumps({"prompt": "A campfire crackles softly beside a mountain stream."}),
                    json.dumps({"prompt": "A steam locomotive whistles while crossing a stone viaduct."}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        train_rows, val_rows, summary = prep_mod.build_combo1_splits(
            train_sources=(prep_mod.SourceSpec("smd_h3_t2va", "local", "train", 10),),
            val_sources=(prep_mod.SourceSpec("t2av_compass", "local", "test", 4),),
            local_overrides={"smd_h3_t2va": train_src, "t2av_compass": val_src},
            seed=7,
        )
        assert summary["val_total"] == 4
        assert summary["train_total"] == 3  # 1 duplicate leaked from val was removed
        assert {r["prompt_sha256"] for r in train_rows}.isdisjoint({r["prompt_sha256"] for r in val_rows})
        assert set(summary["val_buckets"].keys()) == {
            "540p_16:9_4.0s",
            "540p_16:9_6.0s",
            "720p_16:9_8.0s",
            "720p_16:9_10.0s",
        }

        spec = PromptEncoderSpec(
            encoder_revision="rev-encoder-0",
            tokenizer_revision="rev-tokenizer-0",
            config_digest="0" * 64,
            model_id="tiny-test-encoder",
            feature_layer=61,
            hidden_size=8,
            dtype="bfloat16",
            prompt_template_digest="2" * 64,
        )
        cache_dir = tmp_path / "prompt_cache"
        cache_mod.build_cache_from_records(
            train_rows,
            output_dir=cache_dir,
            encoder=_TinyFakeEncoder(hidden_size=8),
            spec=spec,
            negative_prompt="blurry, low quality, silent",
            max_prompt_tokens=32,
            verify_roundtrip=True,
        )

        dataset = Magi2PromptCacheDataset(cache_dir, config={"prompt_cache_verify_checksum": True})
        assert len(dataset) == 3  # shared negative entry is excluded from training index
        batch = magi2_prompt_cache_collate_fn([dataset[0], dataset[1]])
        assert batch["prompt_embeds"].shape[0] == 2
        assert batch["prompt_embeds_mask"].dtype == torch.bool
        assert "negative_prompt_embeds" in batch
        assert batch["clip_width"].shape == (2,)
        assert batch["clip_height"].shape == (2,)
        assert batch["clip_seconds"].shape == (2,)

    def test_b300_recipe_hydra_overrides_compose_and_validate(self):
        script_text = (EXAMPLE_DIR / "run_magi2_dmd2_8xb300.sh").read_text(encoding="utf-8")
        env_defaults = {
            "PROMPT_CACHE_DIR": "/tmp/prompt_cache",
            "MODEL_PATH": "/tmp/MAGI-2",
            "OUTPUT_DIR": "/tmp/out",
            "PROJECT_NAME": "magi2_dmd2",
            "EXPERIMENT_NAME": "magi2_dmd2_540p_8xb300",
            "NUM_GPUS": "8",
            "NNODES": "1",
            "TRAIN_BATCH_SIZE": "8",
            "MICRO_BATCH_SIZE_PER_GPU": "1",
            "DATALOADER_NUM_WORKERS": "4",
            "VIDEO_WIDTH": "896",
            "VIDEO_HEIGHT": "512",
            "NUM_FRAMES": "100",
            "BACKWARD_SIM_STEPS": "4",
            "BACKWARD_SIM_STEP_SAMPLING": "fixed_last",
            "LORA_RANK": "32",
            "LORA_ALPHA": "64",
            "STUDENT_LR": "1e-5",
            "FAKE_SCORE_LR": "2e-5",
            "WEIGHT_DECAY": "0.01",
            "LR_WARMUP_STEPS": "50",
            "MAX_GRAD_NORM": "1.0",
            "FAKE_UPDATE_RATIO": "5",
            "TEACHER_GUIDANCE_SCALE": "1.0",
            "CFG_NORM": "none",
            "SCORE_TIMESTEP_MODE": "teacher_grid",
            "EMA_DECAY": "0.995",
            "EMA_START_STEP": "50",
            "VIDEO_WEIGHT": "1.0",
            "AUDIO_WEIGHT": "1.0",
            "TOTAL_EPOCHS": "100",
            "TOTAL_TRAINING_STEPS": "2000",
            "SAVE_FREQ": "100",
            "SEED": "42",
        }
        marker = "python3 -m verl_omni.trainer.main_diffusion_v1"
        cmd_block = script_text.split(marker, maxsplit=1)[1].replace("\\\n", " ")
        tokens = [tok for tok in shlex.split(cmd_block) if tok != "$@"]
        overrides: list[str] = []
        for tok in tokens:
            for key, val in env_defaults.items():
                tok = tok.replace(f"${key}", val)
            overrides.append(tok)

        config_dir = os.path.join(os.path.dirname(os.path.abspath(verl_omni.__file__)), "trainer", "config")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(config_name="diffusion_trainer", overrides=overrides)
        validate_config(cfg)
        assert cfg.algorithm.sample_source == "offline"
        assert cfg.algorithm.distillation_method == "dmd2"
        assert cfg.actor_rollout_ref.model.architecture == "Magi2ForTraining"
        assert cfg.actor_rollout_ref.actor.checkpoint.save_lora_only is True
        assert cfg.dmd.video_timestep_shift == pytest.approx(7.0)
        assert cfg.dmd.audio_timestep_shift == pytest.approx(3.0)


def _run_fsdp2_rank(rank: int, workdir: Path) -> None:
    dist.init_process_group(
        "gloo",
        init_method=(workdir / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        _verify_fsdp2_magi2_dmd2_e2e(rank, workdir)
    finally:
        dist.destroy_process_group()


def _adapter_snapshot(module: torch.nn.Module, adapter_name: str) -> dict[str, torch.Tensor]:
    snap: dict[str, torch.Tensor] = {}
    token = f".{adapter_name}."
    for name, param in module.named_parameters():
        if ".lora_" in name and token in name:
            full = param.full_tensor() if isinstance(param, DTensor) else param
            snap[name] = full.detach().cpu().clone()
    return snap


def _verify_fsdp2_magi2_dmd2_e2e(rank: int, workdir: Path) -> None:
    mesh = init_device_mesh("cpu", (2,))
    ckpt_dir = workdir / "base_ckpt"
    expected_base = torch.load(workdir / "expected_base.pt", weights_only=True)

    engine = object.__new__(PPODiffusersFSDPEngine)
    engine.rank = rank
    engine.device_mesh = mesh
    engine.ulysses_device_mesh = None
    engine.ulysses_sequence_parallel_size = 1
    engine.use_ulysses_sp = False
    engine._is_lora = True
    engine._is_offload_param = False
    engine._is_offload_optimizer = False
    engine._uses_fsdp2_cpu_offload_policy = False
    engine.aux_optimizers = {}
    engine.aux_lr_schedulers = {}
    engine.expected_aux_optimizers = ()
    engine._pending_aux_optimizer_state = None
    engine.raise_on_non_finite_optimizer_step = True
    engine.engine_config = FSDPEngineConfig(
        strategy="fsdp2",
        model_dtype="bf16",
        mixed_precision={"param_dtype": "bfloat16"},
        seed=36,
    )
    engine.optimizer_config = FSDPOptimizerConfig(
        lr=1e-2,
        betas=(0.0, 0.999),
        weight_decay=0.0,
        clip_grad=1.0,
        total_training_steps=10,
        lr_warmup_steps=0,
        lr_scheduler_type="constant",
    )
    engine.model_config = SimpleNamespace(
        path=str(ckpt_dir),
        local_path=str(ckpt_dir),
        architecture="Magi2ForTraining",
        algorithm="dmd2",
        external_lib=None,
        override_config={},
        enable_gradient_checkpointing=True,
        use_regional_compile=False,
        lora_rank=2,
        lora_alpha=4,
        lora_init_weights=False,
        lora_dtype="fp32",
        target_modules=list(MAGI2_DEFAULT_LORA_TARGET_MODULES),
        target_parameters=None,
        exclude_modules=None,
        policy_state_adapters=("default", "fake", "ema"),
        pipeline=SimpleNamespace(width=32, height=32, num_frames=1, frame_rate=25.0, num_inference_steps=2),
        get=lambda k, default=None: getattr(engine.model_config, k, default),
    )

    with (
        patch("verl_omni.workers.engine.fsdp.diffusers_impl.log_gpu_memory_usage"),
        patch("verl.workers.engine.fsdp.utils.fsdp_utils.load_fsdp_model_to_gpu"),
        patch.object(engine, "_build_module", side_effect=AssertionError("legacy loader should not run")),
        patch(
            "verl_omni.workers.engine.fsdp.diffusers_impl.fsdp2_load_full_state_dict",
            side_effect=AssertionError("full state loader should not run"),
        ),
    ):
        engine._build_model_optimizer()

    # Verify nonpersistent RoPE buffer restored and initial adapters satisfy student == fake == ema == base.
    torch.testing.assert_close(
        engine.module.pre_adapter.rope.bands.cpu(),
        magi2_rope_bands(engine.module.pre_adapter.rope.bands.numel()),
    )
    init_default = _adapter_snapshot(engine.module, "default")
    init_ema = _adapter_snapshot(engine.module, "ema")
    assert init_default and set(init_default) == {k.replace(".ema.", ".default.") for k in init_ema}
    for key, tensor in init_default.items():
        assert torch.isfinite(tensor).all()
        if ".lora_B." in key:
            assert torch.count_nonzero(tensor).item() == 0
        else:
            assert torch.count_nonzero(tensor).item() > 0
        torch.testing.assert_close(tensor, init_ema[key.replace(".default.", ".ema.")])

    actor_cfg = DiffusionActorConfig(
        strategy="fsdp2",
        rollout_n=1,
        diffusion_loss=DiffusionLossConfig(loss_mode="dmd2", video_weight=1.0, audio_weight=1.0),
    )
    loss_fn = partial(diffusion_loss, config=actor_cfg)

    ema_after_step1: dict[str, torch.Tensor] | None = None
    for step_idx in (1, 2):
        batch = TensorDict(
            {
                "prompt_embeds": torch.full((2, 3, 8), 0.25 * step_idx + 0.1 * rank, dtype=torch.bfloat16),
                "prompt_embeds_mask": torch.tensor([[True, True, True], [True, True, False]], dtype=torch.bool),
                "clip_width": torch.tensor([32, 32], dtype=torch.int64),
                "clip_height": torch.tensor([32, 32], dtype=torch.int64),
                "clip_seconds": torch.tensor([0.04, 0.04], dtype=torch.float32),
            },
            batch_size=[2],
        )
        tu.assign_non_tensor(
            batch,
            micro_batch_size_per_gpu=1,
            dmd_fake_update_ratio=2,
            dmd_fake_score_lr=1e-2,
            dmd_fake_score_betas=(0.0, 0.999),
            dmd_fake_score_weight_decay=0.0,
            dmd_max_grad_norm=1.0,
            dmd_teacher_guidance_scale=1.0,
            dmd_cfg_norm="none",
            dmd_normalization_epsilon=1e-6,
            dmd_video_timestep_shift=7.0,
            dmd_audio_timestep_shift=3.0,
            dmd_score_timestep_mode="teacher_grid",
            dmd_teacher_num_inference_steps=4,
            dmd_backward_sim_steps=2,
            dmd_backward_sim_step_sampling="uniform",
            dmd_ema_decay=0.5,
            dmd_ema_start_step=1,
            dmd_seed=17,
            dmd_update_index=step_idx,
        )
        with (
            patch("verl.workers.engine.fsdp.utils.fsdp_utils.load_fsdp_model_to_gpu"),
            patch("verl.workers.engine.fsdp.utils.fsdp_utils.get_device_id", return_value=torch.device("cpu")),
            patch("verl_omni.workers.engine.fsdp.diffusers_impl.get_device_id", return_value=torch.device("cpu")),
        ):
            outputs = engine.train_batch(batch, loss_fn)
        metrics = outputs["metrics"]
        for required_metric in (
            "dmd/loss",
            "dmd/video_loss",
            "dmd/audio_loss",
            "fake_score/loss",
            "fake_score/grad_norm",
            "grad_norm",
        ):
            assert required_metric in metrics, f"Missing metric {required_metric}"
        if step_idx == 1:
            ema_after_step1 = _adapter_snapshot(engine.module, "ema")

    final_default = _adapter_snapshot(engine.module, "default")
    final_fake = _adapter_snapshot(engine.module, "fake")
    final_ema = _adapter_snapshot(engine.module, "ema")
    assert ema_after_step1 is not None

    # Fake critic updated, student updated, and EMA tracked step 2 with decay=0.5.
    assert any(torch.count_nonzero(v).item() > 0 for k, v in final_fake.items() if ".lora_B." in k)
    assert any(torch.count_nonzero(v).item() > 0 for k, v in final_default.items() if ".lora_B." in k)
    for k_ema, ema_val in final_ema.items():
        k_def = k_ema.replace(".ema.", ".default.")
        expected_ema = 0.5 * ema_after_step1[k_ema] + 0.5 * final_default[k_def]
        torch.testing.assert_close(ema_val, expected_ema, rtol=1e-4, atol=1e-4)

    # Base checkpoint weights stayed completely frozen.
    for key, tensor in engine.module.state_dict().items():
        if ".lora_" in key:
            continue
        clean = key.replace("_fsdp_wrapped_module.", "").replace(".base_layer.", ".")
        full = tensor.full_tensor() if isinstance(tensor, DTensor) else tensor
        torch.testing.assert_close(full.cpu(), expected_base[clean], rtol=0, atol=0)

    # Save LoRA-only FSDP2 checkpoint and verify CPU-only vLLM-Omni EMA export on rank 0.
    save_dir = workdir / "saved_ckpt"
    ckpt_mgr = FSDPCheckpointManager(
        model=engine.module,
        optimizer=engine.optimizer,
        lr_scheduler=engine.lr_scheduler,
        checkpoint_config=CheckpointConfig(
            save_contents=["model"],
            load_contents=["model"],
            save_lora_only=True,
        ),
    )
    ckpt_mgr.save_checkpoint(local_path=str(save_dir), global_step=2)
    dist.barrier()

    if rank == 0:
        export_mod = _load_example_module("export_vllm_lora.py")
        export_dir = workdir / "vllm_ema_lora"
        summary = export_magi2_fsdp_lora_for_vllm(save_dir, export_dir, adapter_name="ema", dtype=torch.float32)
        verif = export_mod.verify_exported_vllm_lora(export_dir)
        assert verif["verified"] is True
        assert summary["adapter_tensors"] == len(final_ema)
        with safe_open(export_dir / "adapter_model.safetensors", framework="pt", device="cpu") as archive:
            for exp_key in archive.keys():
                assert exp_key.startswith(MAGI2_VLLM_LORA_PREFIX)
                suffix = exp_key.removeprefix(MAGI2_VLLM_LORA_PREFIX)
                factor = "lora_A" if suffix.endswith(".lora_A.weight") else "lora_B"
                mod_path = suffix[: -len(f".{factor}.weight")]
                ema_key = f"{mod_path}.{factor}.ema.weight"
                torch.testing.assert_close(archive.get_tensor(exp_key), final_ema[ema_key], rtol=0, atol=0)
    dist.barrier()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_magi2_dmd2_two_rank_fsdp2_train_checkpoint_and_vllm_export(tmp_path: Path) -> None:
    arch = _tiny_arch()
    ckpt_dir = tmp_path / "base_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _, state = _write_tiny_magi2_checkpoint(ckpt_dir, arch)
    torch.save(state, tmp_path / "expected_base.pt")
    torch.multiprocessing.spawn(_run_fsdp2_rank, args=(tmp_path,), nprocs=2)
