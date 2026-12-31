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
"""CPU-only wiring tests for ``CompositeFSDPEngine`` (Dual-GRPO AR + DiT).

Mirrors ``tests/workers/test_composite_fsdp_engine.py`` without GPU, Ray, or model
weights. Uses ``unittest.mock`` to verify stage switching, delegation, checkpoint
layout, and Dual-GRPO batch-size relationships.
"""

from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from tensordict import TensorDict
from transformers import Qwen2_5_VLConfig
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.config import FSDPOptimizerConfig
from verl.workers.engine.base import BaseEngine

from verl_omni.workers.config.diffusion.model import (
    DiffusionModelARConfig,
    DiffusionModelAROptimizerConfig,
    DiffusionModelConfig,
)
from verl_omni.workers.engine.fsdp.diffusers_impl import (
    CompositeARFSDPEngineWithLMHead,
    CompositeFSDPEngine,
    _CompositeEngineCtx,
)

from .test_composite_fsdp_engine import create_ar_infer_batch, create_ar_train_batch

ROLLOUT_N = 2
ROLLOUT_M = 4


def _make_diffusion_model_config(**ar_overrides) -> DiffusionModelConfig:
    cfg = object.__new__(DiffusionModelConfig)
    object.__setattr__(cfg, "text_encoder_subfolder", "text_encoder")
    object.__setattr__(cfg, "trust_remote_code", False)
    object.__setattr__(cfg, "ar", DiffusionModelARConfig(**ar_overrides))
    return cfg


def _make_composite_engine(*, freeze_diffusion: bool = False) -> CompositeFSDPEngine:
    engine = CompositeFSDPEngine.__new__(CompositeFSDPEngine)
    engine.freeze_diffusion = freeze_diffusion
    engine.rank = 0
    engine.ar_engine = MagicMock(name="ar_engine")
    engine.dit_engine = None if freeze_diffusion else MagicMock(name="dit_engine")
    engine.ar_stage = True
    engine.current_engine = engine.ar_engine
    engine.mode = None
    engine._mode_depth = 0
    engine._stage_switch_pending = False
    return engine


def _dual_grpo_batch_sizes(*, device_count: int = 1) -> tuple[int, int]:
    """Return (ar_batch_size, dit_batch_size) matching the GPU integration test."""
    ar_batch_size = ROLLOUT_M * device_count
    dit_batch_size = ar_batch_size * ROLLOUT_N
    return ar_batch_size, dit_batch_size


@contextmanager
def _patch_base_engine_method(method_name: str):
    with patch.object(BaseEngine, method_name) as mock_method:
        yield mock_method


class TestCompositeEngineRegistry:
    def test_engine_registered_for_diffusion_composite_model(self):
        from verl.workers.engine.base import EngineRegistry

        from verl_omni.workers.engine.fsdp import diffusers_impl  # noqa: F401

        engines = EngineRegistry._engines
        assert "diffusion_composite_model" in engines
        composite_registry = engines["diffusion_composite_model"]
        for backend in ("fsdp", "fsdp2"):
            assert backend in composite_registry
            for device in ("cuda", "npu"):
                entry = composite_registry[backend].get(device)
                assert entry is not None
                assert entry.__name__ == "CompositeFSDPEngine"

    def test_engine_workers_lists_composite_model_type(self):
        import inspect

        from verl_omni.workers import engine_workers

        init_model_src = inspect.getsource(engine_workers.ActorRolloutRefWorker.init_model)
        assert "diffusion_composite_model" in init_model_src


class TestBuildARHfModelConfig:
    config = Qwen2_5_VLConfig(architectures=["Qwen2_5_VLForConditionalGeneration"])
    tmp_dir = tempfile.mkdtemp(prefix="composite_fsdp_engine_cpu_")

    def test_points_at_text_encoder_subfolder(self):
        engine = CompositeFSDPEngine.__new__(CompositeFSDPEngine)
        dm_cfg = _make_diffusion_model_config(
            override_config={"attn_implementation": "sdpa"},
        )
        object.__setattr__(dm_cfg, "local_path", self.tmp_dir)
        object.__setattr__(dm_cfg, "lora_rank", 8)
        object.__setattr__(dm_cfg, "lora_alpha", 16)
        object.__setattr__(dm_cfg, "exclude_modules", ".*visual.*")
        object.__setattr__(dm_cfg, "lora", {"merge": True})
        local_te_dir = os.path.join(self.tmp_dir, "text_encoder")
        self.config.save_pretrained(local_te_dir)
        hf_cfg = engine.build_ar_hf_model_config(dm_cfg)

        assert hf_cfg.path == local_te_dir
        assert hf_cfg.load_tokenizer is False
        assert hf_cfg.use_fused_kernels is False
        assert hf_cfg.override_config == {"attn_implementation": "sdpa"}
        assert hf_cfg.lora_rank == 8
        assert hf_cfg.lora_alpha == 16
        assert hf_cfg.exclude_modules == ".*visual.*"
        assert hf_cfg.lora.get("merge") is True

    def test_ar_target_modules_override_the_dit_list(self):
        engine = CompositeFSDPEngine.__new__(CompositeFSDPEngine)
        dm_cfg = _make_diffusion_model_config(target_modules=["q_proj", "k_proj"])
        object.__setattr__(dm_cfg, "local_path", self.tmp_dir)
        object.__setattr__(dm_cfg, "target_modules", ["attn1.to_q"])
        local_te_dir = os.path.join(self.tmp_dir, "text_encoder")
        self.config.save_pretrained(local_te_dir)

        hf_cfg = engine.build_ar_hf_model_config(dm_cfg)

        assert hf_cfg.target_modules == ["q_proj", "k_proj"]

    def test_respects_custom_text_encoder_subfolder(self):
        engine = CompositeFSDPEngine.__new__(CompositeFSDPEngine)
        dm_cfg = _make_diffusion_model_config()
        object.__setattr__(dm_cfg, "local_path", self.tmp_dir)
        object.__setattr__(dm_cfg, "text_encoder_subfolder", "custom_te")
        local_te_dir = os.path.join(self.tmp_dir, "custom_te")
        self.config.save_pretrained(local_te_dir)

        hf_cfg = engine.build_ar_hf_model_config(dm_cfg)

        assert hf_cfg.path == local_te_dir


class TestBuildAROptimizerConfig:
    def test_unset_fields_inherit_dit_optimizer(self):
        base = FSDPOptimizerConfig(lr=3e-6, weight_decay=1e-4, total_training_steps=10)
        model_cfg = _make_diffusion_model_config()

        merged = CompositeFSDPEngine.build_ar_optimizer_config(base, model_cfg)

        assert merged is not base
        assert merged.lr == pytest.approx(3e-6)
        assert merged.weight_decay == pytest.approx(1e-4)
        assert merged.total_training_steps == 10
        assert base.lr == pytest.approx(3e-6)

    def test_set_fields_override_dit_optimizer(self):
        base = FSDPOptimizerConfig(lr=3e-6, weight_decay=1e-4, total_training_steps=10, clip_grad=1.0)
        model_cfg = _make_diffusion_model_config(
            optim=DiffusionModelAROptimizerConfig(lr=2e-6, weight_decay=0.0),
        )

        merged = CompositeFSDPEngine.build_ar_optimizer_config(base, model_cfg)

        assert merged.lr == pytest.approx(2e-6)
        assert merged.weight_decay == pytest.approx(0.0)
        assert merged.clip_grad == pytest.approx(1.0)
        assert merged.total_training_steps == 10
        assert base.lr == pytest.approx(3e-6)
        assert base.weight_decay == pytest.approx(1e-4)


class TestNextStage:
    def test_next_stage_toggles_current_engine(self):
        engine = _make_composite_engine()

        engine.next_stage()
        assert engine.ar_stage is False
        assert engine.current_engine is engine.dit_engine

        engine.next_stage()
        assert engine.ar_stage is True
        assert engine.current_engine is engine.ar_engine

    def test_full_trainer_cycle_returns_to_ar_stage(self):
        engine = _make_composite_engine()
        for _ in range(4):
            engine.next_stage()
        assert engine.ar_stage is True
        assert engine.current_engine is engine.ar_engine

    def test_freeze_diffusion_keeps_ar_stage(self):
        engine = _make_composite_engine(freeze_diffusion=True)
        for _ in range(3):
            engine.next_stage()
        assert engine.ar_stage is True
        assert engine.current_engine is engine.ar_engine
        assert engine.dit_engine is None

    def test_toggle_on_false_keeps_current_engine(self):
        engine = _make_composite_engine()
        ar_batch_size, _ = _dual_grpo_batch_sizes(device_count=1)
        ar_data = create_ar_infer_batch(ar_batch_size, micro_batch_size_per_gpu=2)
        tu.assign_non_tensor(ar_data, toggle_on=False)

        with _patch_base_engine_method("infer_batch") as mock_infer:
            mock_infer.return_value = {"log_probs": torch.zeros(1)}
            engine.infer_batch(ar_data, loss_function=None)

        assert engine.ar_stage is True
        assert engine.current_engine is engine.ar_engine

    def test_next_stage_honors_toggle_on_false(self):
        engine = _make_composite_engine()
        data = TensorDict({}, batch_size=[])
        tu.assign_non_tensor(data, toggle_on=False)
        engine.next_stage(data)
        assert engine.ar_stage is True
        assert engine.current_engine is engine.ar_engine


class TestDualGRPOBatchSizes:
    def test_ar_and_dit_batch_sizes_differ(self):
        ar_batch_size, dit_batch_size = _dual_grpo_batch_sizes(device_count=2)
        assert ar_batch_size == ROLLOUT_M * 2
        assert dit_batch_size == ar_batch_size * ROLLOUT_N
        assert ar_batch_size != dit_batch_size

    def test_ar_infer_batch_matches_rollout_m(self):
        ar_batch_size, _ = _dual_grpo_batch_sizes(device_count=1)
        batch = create_ar_infer_batch(ar_batch_size, micro_batch_size_per_gpu=2)
        assert batch.batch_size[0] == ar_batch_size

    def test_dit_infer_batch_matches_rollout_n_times_ar(self):
        ar_batch_size, dit_batch_size = _dual_grpo_batch_sizes(device_count=1)
        model_cfg = _make_diffusion_model_config()
        object.__setattr__(model_cfg, "path", "Qwen/Qwen-Image")
        object.__setattr__(model_cfg, "algorithm", "dual_grpo")

        with patch(
            "tests.workers.test_composite_fsdp_engine.build_scheduler",
            return_value=MagicMock(timesteps=torch.linspace(1, 0, 10)),
        ):
            from .test_composite_fsdp_engine import create_dit_infer_batch

            batch = create_dit_infer_batch(
                dit_batch_size,
                model_cfg,
                micro_batch_size_per_gpu=2,
            )
        assert batch.batch_size[0] == dit_batch_size
        assert batch.batch_size[0] == ar_batch_size * ROLLOUT_N


class TestInferBatchStageSwitching:
    def test_infer_batch_routes_ar_then_dit_like_trainer(self):
        engine = _make_composite_engine()
        ar_batch_size, dit_batch_size = _dual_grpo_batch_sizes(device_count=1)
        ar_data = create_ar_infer_batch(ar_batch_size, micro_batch_size_per_gpu=2)
        dit_data = TensorDict({"old_log_probs": torch.zeros(dit_batch_size, 10)}, batch_size=dit_batch_size)

        with _patch_base_engine_method("infer_batch") as mock_infer:
            mock_infer.side_effect = [{"log_probs": torch.zeros(1)}, {"log_probs": torch.zeros(2)}]

            assert engine.current_engine is engine.ar_engine
            ar_out = engine.infer_batch(ar_data, loss_function=None)
            assert ar_out == {"log_probs": torch.zeros(1)}
            mock_infer.assert_called_once_with(ar_data, None)
            assert engine.current_engine is engine.dit_engine

            mock_infer.reset_mock()
            dit_out = engine.infer_batch(dit_data, loss_function=None)
            assert (dit_out["log_probs"] == torch.zeros(2)).all()
            mock_infer.assert_called_once_with(dit_data, None)
            assert engine.current_engine is engine.ar_engine

    def test_infer_batch_delegates_to_current_engine_via_super(self):
        engine = _make_composite_engine()
        data = TensorDict({"x": torch.zeros(2)}, batch_size=2)
        loss_fn = MagicMock()

        with _patch_base_engine_method("infer_batch") as mock_infer:
            mock_infer.return_value = {"ok": True}
            engine.infer_batch(data, loss_function=loss_fn)

        mock_infer.assert_called_once_with(data, loss_fn)


class TestTrainBatchStageSwitching:
    def test_train_batch_routes_ar_then_dit_like_trainer(self):
        engine = _make_composite_engine()
        ar_batch_size, dit_batch_size = _dual_grpo_batch_sizes(device_count=1)
        ar_data = create_ar_train_batch(ar_batch_size, micro_batch_size_per_gpu=2)
        dit_data = TensorDict(
            {
                "old_log_probs": torch.randn(dit_batch_size, 10),
                "advantages": torch.randn(dit_batch_size, 10),
            },
            batch_size=dit_batch_size,
        )
        loss_fn = MagicMock()

        with _patch_base_engine_method("train_batch") as mock_train:
            mock_train.side_effect = [{"metrics": {"ar": 1.0}}, {"metrics": {"dit": 2.0}}]

            assert engine.current_engine is engine.ar_engine
            ar_out = engine.train_batch(ar_data, loss_fn)
            assert ar_out["metrics"]["ar"] == pytest.approx(1.0)
            mock_train.assert_called_once_with(ar_data, loss_fn)
            assert engine.current_engine is engine.dit_engine

            mock_train.reset_mock()
            dit_out = engine.train_batch(dit_data, loss_fn)
            assert dit_out["metrics"]["dit"] == pytest.approx(2.0)
            mock_train.assert_called_once_with(dit_data, loss_fn)
            assert engine.current_engine is engine.ar_engine

    def test_nested_train_mode_keeps_ar_engine_for_every_mini_batch(self):
        """train_mini_batch holds one outer train_mode across every mini-batch."""
        engine = _make_composite_engine()
        ar_batch_size, _ = _dual_grpo_batch_sizes(device_count=1)
        ar_data = create_ar_train_batch(ar_batch_size, micro_batch_size_per_gpu=2)
        loss_fn = MagicMock()

        with _patch_base_engine_method("train_batch") as mock_train:
            mock_train.return_value = {"metrics": {"ar": 1.0}}
            with engine.train_mode():
                engine.train_batch(ar_data, loss_fn)
                assert engine.current_engine is engine.ar_engine
                engine.train_batch(ar_data, loss_fn)
                assert engine.current_engine is engine.ar_engine
            assert mock_train.call_count == 2

        assert engine.current_engine is engine.dit_engine
        assert engine.ar_stage is False


class TestCompositeEngineDelegation:
    def test_forward_backward_batch_delegates_to_current_engine(self):
        engine = _make_composite_engine()
        data = TensorDict({}, batch_size=1)
        loss_fn = MagicMock()
        engine.ar_engine.forward_backward_batch.return_value = ["ar"]

        result = engine.forward_backward_batch(data, loss_fn, forward_only=True)

        engine.ar_engine.forward_backward_batch.assert_called_once_with(data, loss_fn, forward_only=True)
        assert result == ["ar"]

    def test_optimizer_helpers_delegate_to_current_engine(self):
        engine = _make_composite_engine()
        engine.ar_engine.optimizer_step.return_value = 0.5
        engine.ar_engine.lr_scheduler_step.return_value = 1e-4

        engine.optimizer_zero_grad()
        assert engine.ar_engine.optimizer_zero_grad.called

        assert engine.optimizer_step() == pytest.approx(0.5)
        assert engine.lr_scheduler_step() == pytest.approx(1e-4)

    def test_get_data_parallel_helpers_delegate(self):
        engine = _make_composite_engine()
        engine.dit_engine.get_data_parallel_rank.return_value = 1
        engine.current_engine = engine.dit_engine

        assert engine.get_data_parallel_rank() == 1
        engine.dit_engine.get_data_parallel_rank.assert_called_once()

    def test_save_checkpoint_writes_split_subdirs(self):
        engine = _make_composite_engine()

        with (
            patch("torch.distributed.barrier"),
            patch("verl_omni.workers.engine.fsdp.diffusers_impl.aggressive_empty_cache"),
            patch("verl_omni.workers.engine.fsdp.diffusers_impl.gc.collect"),
        ):
            engine.save_checkpoint("/tmp/ckpt", global_step=3)

        engine.dit_engine.save_checkpoint.assert_called_once()
        dit_kwargs = engine.dit_engine.save_checkpoint.call_args.kwargs
        assert dit_kwargs["local_path"] == os.path.join("/tmp/ckpt", "transformer")

        engine.ar_engine.save_checkpoint.assert_called_once()
        ar_kwargs = engine.ar_engine.save_checkpoint.call_args.kwargs
        assert ar_kwargs["local_path"] == os.path.join("/tmp/ckpt", "text_encoder")

    def test_save_checkpoint_freeze_diffusion_writes_ar_only(self):
        engine = _make_composite_engine(freeze_diffusion=True)

        with (
            patch("torch.distributed.barrier"),
            patch("verl_omni.workers.engine.fsdp.diffusers_impl.aggressive_empty_cache"),
            patch("verl_omni.workers.engine.fsdp.diffusers_impl.gc.collect"),
        ):
            engine.save_checkpoint("/tmp/ckpt", global_step=3)

        engine.ar_engine.save_checkpoint.assert_called_once()
        ar_kwargs = engine.ar_engine.save_checkpoint.call_args.kwargs
        assert ar_kwargs["local_path"] == os.path.join("/tmp/ckpt", "text_encoder")

    def test_save_checkpoint_freeze_diffusion_clears_leftover_transformer(self):
        engine = _make_composite_engine(freeze_diffusion=True)

        with tempfile.TemporaryDirectory() as ckpt_dir:
            leftover = os.path.join(ckpt_dir, "transformer")
            os.makedirs(leftover)
            with open(os.path.join(leftover, "dummy.pt"), "w", encoding="utf-8") as f:
                f.write("joint")

            with (
                patch("torch.distributed.barrier"),
                patch("verl_omni.workers.engine.fsdp.diffusers_impl.aggressive_empty_cache"),
                patch("verl_omni.workers.engine.fsdp.diffusers_impl.gc.collect"),
            ):
                engine.save_checkpoint(ckpt_dir, global_step=3)

            assert not os.path.exists(leftover)
            engine.ar_engine.save_checkpoint.assert_called_once()
            ar_kwargs = engine.ar_engine.save_checkpoint.call_args.kwargs
            assert ar_kwargs["local_path"] == os.path.join(ckpt_dir, "text_encoder")

    def test_load_checkpoint_reads_split_subdirs(self):
        engine = _make_composite_engine()

        with tempfile.TemporaryDirectory() as ckpt_dir:
            os.makedirs(os.path.join(ckpt_dir, "transformer"))
            os.makedirs(os.path.join(ckpt_dir, "text_encoder"))
            with patch("torch.distributed.barrier"):
                engine.load_checkpoint(ckpt_dir)

            engine.dit_engine.load_checkpoint.assert_called_once()
            assert engine.dit_engine.load_checkpoint.call_args.kwargs["local_path"] == os.path.join(
                ckpt_dir, "transformer"
            )
            engine.ar_engine.load_checkpoint.assert_called_once()
            assert engine.ar_engine.load_checkpoint.call_args.kwargs["local_path"] == os.path.join(
                ckpt_dir, "text_encoder"
            )

    def test_load_checkpoint_freeze_diffusion_reads_ar_only_layout(self):
        engine = _make_composite_engine(freeze_diffusion=True)

        with tempfile.TemporaryDirectory() as ckpt_dir:
            os.makedirs(os.path.join(ckpt_dir, "text_encoder"))
            with patch("torch.distributed.barrier"):
                engine.load_checkpoint(ckpt_dir)

            engine.ar_engine.load_checkpoint.assert_called_once()
            assert engine.ar_engine.load_checkpoint.call_args.kwargs["local_path"] == os.path.join(
                ckpt_dir, "text_encoder"
            )

    def test_load_checkpoint_freeze_diffusion_rejects_joint_layout(self):
        engine = _make_composite_engine(freeze_diffusion=True)

        with tempfile.TemporaryDirectory() as ckpt_dir:
            os.makedirs(os.path.join(ckpt_dir, "transformer"))
            os.makedirs(os.path.join(ckpt_dir, "text_encoder"))
            with pytest.raises(ValueError, match="trainer.default_local_dir"):
                engine.load_checkpoint(ckpt_dir)

        engine.ar_engine.load_checkpoint.assert_not_called()

    def test_load_checkpoint_joint_rejects_ar_only_layout(self):
        engine = _make_composite_engine()

        with tempfile.TemporaryDirectory() as ckpt_dir:
            os.makedirs(os.path.join(ckpt_dir, "text_encoder"))
            with pytest.raises(ValueError, match="trainer.default_local_dir"):
                engine.load_checkpoint(ckpt_dir)

        engine.dit_engine.load_checkpoint.assert_not_called()
        engine.ar_engine.load_checkpoint.assert_not_called()

    def test_get_per_tensor_param_prefixes_ar_weights(self):
        engine = _make_composite_engine()
        from verl_omni.workers.config.diffusion.model import DiffusionModelConfig

        model_cfg = object.__new__(DiffusionModelConfig)
        object.__setattr__(model_cfg, "lora_rank", 0)
        object.__setattr__(model_cfg, "lora_alpha", 16)
        object.__setattr__(model_cfg, "target_modules", "all-linear")
        object.__setattr__(model_cfg, "target_parameters", None)
        object.__setattr__(model_cfg, "exclude_modules", None)
        engine.model_config = model_cfg
        engine.dit_engine.get_per_tensor_param.return_value = (
            iter([("transformer.weight", torch.tensor(1.0))]),
            None,
        )
        engine.ar_engine.get_per_tensor_param.return_value = (
            iter([("lm_head.weight", torch.tensor(2.0))]),
            None,
        )

        params, peft = engine.get_per_tensor_param()
        merged = dict(params)

        assert merged["transformer.weight"] == pytest.approx(1.0)
        assert merged["text_encoder.lm_head.weight"] == pytest.approx(2.0)
        assert peft is None

    def test_get_per_tensor_param_merges_shared_peft(self):
        engine = _make_composite_engine()
        from verl_omni.workers.config.diffusion.model import DiffusionModelConfig

        model_cfg = object.__new__(DiffusionModelConfig)
        object.__setattr__(model_cfg, "lora_rank", 8)
        object.__setattr__(model_cfg, "lora_alpha", 16)
        object.__setattr__(model_cfg, "target_modules", "all-linear")
        object.__setattr__(model_cfg, "target_parameters", None)
        object.__setattr__(model_cfg, "exclude_modules", ".*visual.*")
        engine.model_config = model_cfg
        engine.dit_engine.get_per_tensor_param.return_value = (iter([]), {"r": 8, "lora_alpha": 16})
        engine.ar_engine.get_per_tensor_param.return_value = (iter([]), {"r": 8, "lora_alpha": 16})

        _, peft = engine.get_per_tensor_param()

        assert peft["r"] == 8
        assert peft["lora_alpha"] == 16
        assert peft["exclude_modules"] == ".*visual.*"

    def test_get_per_tensor_param_shard_prefixes_ar_weights(self):
        from verl.workers.engine.spec import ShardSpec

        engine = _make_composite_engine()
        from verl_omni.workers.config.diffusion.model import DiffusionModelConfig

        model_cfg = object.__new__(DiffusionModelConfig)
        object.__setattr__(model_cfg, "lora_rank", 0)
        object.__setattr__(model_cfg, "lora", {})
        engine.model_config = model_cfg
        # Full-weight modules: no peft_config on either side.
        engine.dit_engine.module = MagicMock(spec=[])
        engine.ar_engine.module = MagicMock(spec=[])

        dit_local = torch.tensor([1.0, 2.0])
        ar_local = torch.tensor([3.0, 4.0, 5.0])
        dit_spec = ShardSpec(full_shape=(2,))
        ar_spec = ShardSpec(full_shape=(3,))
        engine.dit_engine.get_per_tensor_param_shard.return_value = (
            iter([("transformer.blocks.0.weight", dit_local, dit_spec)]),
            None,
        )
        engine.ar_engine.get_per_tensor_param_shard.return_value = (
            iter([("lm_head.weight", ar_local, ar_spec)]),
            None,
        )

        shards = list(engine.get_per_tensor_param_shard()[0])
        assert [name for name, _, _ in shards] == [
            "transformer.blocks.0.weight",
            "text_encoder.lm_head.weight",
        ]
        assert torch.equal(shards[0][1], dit_local)
        assert torch.equal(shards[1][1], ar_local)
        assert shards[0][2] is dit_spec and shards[1][2] is ar_spec

    def test_get_per_tensor_param_shard_rejects_lora(self):
        from types import SimpleNamespace

        engine = _make_composite_engine()
        from verl_omni.workers.config.diffusion.model import DiffusionModelConfig

        model_cfg = object.__new__(DiffusionModelConfig)
        object.__setattr__(model_cfg, "lora_rank", 8)
        object.__setattr__(model_cfg, "lora", {})
        engine.model_config = model_cfg
        peft_module = SimpleNamespace(
            _fsdp_wrapped_module=SimpleNamespace(peft_config={"default": object()}),
        )
        engine.dit_engine.module = peft_module
        engine.ar_engine.module = peft_module

        with pytest.raises(NotImplementedError, match="full-weight"):
            engine.get_per_tensor_param_shard()

    def test_to_offloads_both_sub_engines(self):
        engine = _make_composite_engine()
        engine.to("cpu", model=True, optimizer=False, grad=False)
        engine.ar_engine.to.assert_called_once_with(device="cpu", model=True, optimizer=False, grad=False)
        engine.dit_engine.to.assert_called_once_with(device="cpu", model=True, optimizer=False, grad=False)


class TestCompositeEngineCtx:
    def test_train_mode_enters_both_sub_engines(self):
        engine = _make_composite_engine()
        ar_ctx = MagicMock()
        dit_ctx = MagicMock()
        engine.ar_engine.train_mode.return_value = ar_ctx
        engine.dit_engine.train_mode.return_value = dit_ctx

        ctx = _CompositeEngineCtx(engine, mode="train", disable_auto_offload=True)
        with ctx:
            assert engine.mode == "train"
            ar_ctx.__enter__.assert_called_once()
        ar_ctx.__exit__.assert_called_once()
        assert engine.mode is None

        engine.next_stage()
        ctx = _CompositeEngineCtx(engine, mode="train", disable_auto_offload=True)
        with ctx:
            assert engine.mode == "train"
            dit_ctx.__enter__.assert_called_once()
        dit_ctx.__exit__.assert_called_once()
        assert engine.mode is None

    def test_eval_mode_enters_both_sub_engines(self):
        engine = _make_composite_engine()
        ar_ctx = MagicMock()
        dit_ctx = MagicMock()
        engine.ar_engine.eval_mode.return_value = ar_ctx
        engine.dit_engine.eval_mode.return_value = dit_ctx

        ctx = _CompositeEngineCtx(engine, mode="eval")
        with ctx:
            engine.ar_engine.eval_mode.assert_called_once_with()
        ar_ctx.__exit__.assert_called_once()

        engine.next_stage()
        ctx = _CompositeEngineCtx(engine, mode="eval")
        with ctx:
            engine.dit_engine.eval_mode.assert_called_once_with()
        dit_ctx.__exit__.assert_called_once()


def _ar_module_with_visual(*, nested: bool) -> torch.nn.Module:
    module = torch.nn.Module()
    module.device = torch.device("cpu")
    if nested:
        module.model = torch.nn.Module()
        module.model.visual = torch.nn.Linear(4, 4)
    else:
        module.visual = torch.nn.Linear(4, 4)
        module.model = torch.nn.Module()
    return module


class TestConfigureArModuleDispatch:
    def test_build_module_dispatches_registered_adapter(self):
        from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

        base = _ar_module_with_visual(nested=True)

        def build_lora_module(module):
            wrapped = torch.nn.Module()
            wrapped.model = module
            return wrapped

        engine = CompositeARFSDPEngineWithLMHead.__new__(CompositeARFSDPEngineWithLMHead)
        engine.diffusion_model_config = SimpleNamespace(
            architecture="QwenImagePipeline", algorithm="dual_grpo", external_lib=None
        )
        assert CompositeARFSDPEngineWithLMHead._build_lora_module is FSDPEngineWithLMHead._build_lora_module

        with patch.object(FSDPEngineWithLMHead, "_build_module", return_value=base):
            module = engine._build_module()
        assert module is base
        assert module.model.forward.__func__ is torch.nn.Module.forward
        assert callable(module.model.visual)
        assert not isinstance(module.model.visual, torch.nn.Module)

        lora_module = build_lora_module(module)
        assert lora_module.model.model.visual is module.model.visual
        out = lora_module.model.model.visual(torch.zeros(2, 3), grid_thw=torch.zeros(1, 3), return_dict=True)
        torch.testing.assert_close(out.pooler_output, torch.tensor([0.0]))
        assert out.pooler_output.device == module.device

    def test_build_module_leaves_other_adapters_unchanged(self):
        from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

        base = _ar_module_with_visual(nested=True)
        visual = base.model.visual
        engine = CompositeARFSDPEngineWithLMHead.__new__(CompositeARFSDPEngineWithLMHead)
        engine.diffusion_model_config = SimpleNamespace(
            architecture="QwenImageEditPlusPipeline", algorithm="flow_grpo", external_lib=None
        )
        with patch.object(FSDPEngineWithLMHead, "_build_module", return_value=base):
            module = engine._build_module()
        assert module.model.visual is visual
        assert module.model.forward.__func__ is torch.nn.Module.forward

    def test_fsdp2_build_fsdp_module_injects_ar_ignored_names(self):
        from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

        from verl_omni.pipelines.model_base import DiffusionModelARBase

        diffusion_config = SimpleNamespace(architecture="QwenImagePipeline", algorithm="dual_grpo")
        engine = CompositeARFSDPEngineWithLMHead.__new__(CompositeARFSDPEngineWithLMHead)
        engine.diffusion_model_config = diffusion_config
        engine.engine_config = SimpleNamespace(strategy="fsdp2")
        module = torch.nn.Linear(2, 2)
        captured = {}

        ar_cls = MagicMock()
        ar_cls.get_fsdp_ignored_module_names.return_value = ["tower"]

        def fake_super_build(self, loaded):
            import verl.workers.engine.fsdp.transformer_impl as transformer_impl

            transformer_impl.apply_fsdp2(loaded, {}, self.engine_config)
            return loaded

        def fake_apply(model, fsdp_kwargs, config, ignored_names=()):
            captured["ignored_names"] = list(ignored_names)
            return model

        with (
            patch.object(DiffusionModelARBase, "peek_class", return_value=ar_cls),
            patch.object(FSDPEngineWithLMHead, "_build_fsdp_module", fake_super_build),
            patch("verl_omni.workers.engine.fsdp.utils.fsdp_utils.apply_fsdp2", fake_apply),
        ):
            out = engine._build_fsdp_module(module)

        assert out is module
        assert captured["ignored_names"] == ["tower"]
        ar_cls.get_fsdp_ignored_module_names.assert_called_once_with(diffusion_config)

    def test_fsdp2_build_fsdp_module_skips_ignored_names_when_ar_unregistered(self):
        from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

        from verl_omni.pipelines.model_base import DiffusionModelARBase

        engine = CompositeARFSDPEngineWithLMHead.__new__(CompositeARFSDPEngineWithLMHead)
        engine.diffusion_model_config = SimpleNamespace(
            architecture="QwenImagePipeline", algorithm="flow_grpo", external_lib=None
        )
        engine.engine_config = SimpleNamespace(strategy="fsdp2")
        module = torch.nn.Linear(2, 2)
        captured = {}

        def fake_super_build(self, loaded):
            import verl.workers.engine.fsdp.transformer_impl as transformer_impl

            transformer_impl.apply_fsdp2(loaded, {}, self.engine_config)
            return loaded

        def fake_apply(model, fsdp_kwargs, config, ignored_names=()):
            captured["ignored_names"] = list(ignored_names)
            return model

        with (
            patch.object(DiffusionModelARBase, "peek_class", return_value=None),
            patch.object(FSDPEngineWithLMHead, "_build_fsdp_module", fake_super_build),
            patch("verl_omni.workers.engine.fsdp.utils.fsdp_utils.apply_fsdp2", fake_apply),
        ):
            out = engine._build_fsdp_module(module)

        assert out is module
        assert captured["ignored_names"] == []

    def test_fsdp1_build_fsdp_module_uses_lm_head_engine(self):
        from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

        engine = CompositeARFSDPEngineWithLMHead.__new__(CompositeARFSDPEngineWithLMHead)
        engine.engine_config = SimpleNamespace(strategy="fsdp")
        module = torch.nn.Linear(2, 2)

        with patch.object(FSDPEngineWithLMHead, "_build_fsdp_module", return_value=module) as lm_build:
            out = engine._build_fsdp_module(module)

        assert out is module
        lm_build.assert_called_once_with(module)

    def test_dual_grpo_ar_and_dit_do_not_ignore_visual_under_fsdp2(self):
        from verl_omni.pipelines.qwen_image_dual_grpo.ar_training_adapter import QwenImageDualGRPOAR
        from verl_omni.pipelines.qwen_image_dual_grpo.diffusers_training_adapter import QwenImageDualGRPO

        assert QwenImageDualGRPO.get_fsdp_ignored_module_names(SimpleNamespace()) == []
        assert QwenImageDualGRPOAR.get_fsdp_ignored_module_names(SimpleNamespace()) == []
