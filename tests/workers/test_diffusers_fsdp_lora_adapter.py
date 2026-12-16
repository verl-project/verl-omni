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
"""Accelerator integration tests for dual-adapter LoRA under FSDP/FSDP2.

Runs on CUDA and, with DEVICE_NAME=npu plus Ascend visibility exported by the
launcher, on NPU via the verl device API.
"""

import os
import shutil
import tempfile
from functools import partial

import pytest
import ray
import torch
from verl.single_controller.base.decorator import Dispatch, register
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.utils import tensordict_utils as tu
from verl.utils.device import get_device_name, get_torch_device, is_cuda_available, is_npu_available

from verl_omni.workers.engine_workers import TrainingWorker
from verl_omni.workers.utils.losses import diffusion_loss
from verl_omni.workers.utils.padding import embeds_padding_2_no_padding

from ..utils.gpu_test_topology import resolve_requested_num_gpus
from .test_diffusers_fsdp_engine import (
    _create_sp_compatible_model,
    _diffusers_sp_supported,
    create_data_samples,
    create_training_config,
)

_DEFAULT_MODEL_PATH = os.path.expanduser("~/models/tiny-random/Qwen-Image")
_LORA_RTOL = 1e-2
_LORA_ATOL = 1e-2
_FILL_BASE = 7.25
_FILL_STEP = -0.1


def _skip_or_fail(reason: str) -> None:
    """Treat missing prerequisites as failures in an explicitly selected NPU smoke."""
    if os.environ.get("DEVICE_NAME") == "npu" or get_device_name() == "npu":
        pytest.fail(reason)
    pytest.skip(reason)


def _require_model_path() -> str:
    """Resolve the NPU checkpoint override while retaining the GPU fixture default."""
    model_path = _DEFAULT_MODEL_PATH
    if os.environ.get("DEVICE_NAME") == "npu" or get_device_name() == "npu":
        model_path = os.path.expanduser(os.environ.get("MODEL_PATH", model_path))
    if not os.path.isdir(model_path):
        _skip_or_fail(
            f"Tiny Qwen-Image model not found at {model_path!r}. Provide the model or adjust _DEFAULT_MODEL_PATH."
        )
    return model_path


class LoRAFSDPTestWorker(TrainingWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def report_fsdp_topology(self):
        import torch.distributed as dist
        from verl.utils.fsdp_utils import fsdp_version

        return {
            "fsdp_version": fsdp_version(self.engine.module),
            "world_size": dist.get_world_size(),
            "strategy": self.engine.engine_config.strategy,
            "fsdp_size": self.engine.engine_config.fsdp_size,
        }

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def collect_lora_params(self, adapter_name: str = "default"):
        params, _ = self.engine.get_per_tensor_param(
            layered_summon=False,
            base_sync_done=True,
            adapter_name=adapter_name,
        )
        return {name: tensor.detach().cpu() for name, tensor in params}

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def fill_lora_adapter(self, adapter_name: str, base: float, step: float):
        with self.engine._adapter_state_context():
            peft_model = getattr(self.engine.module, "_fsdp_wrapped_module", self.engine.module)
            peft_model.set_adapter(adapter_name)
            idx = 0
            for param in peft_model.parameters():
                if param.requires_grad:
                    param.data.fill_(base + idx * step)
                    idx += 1
            return idx

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def copy_default_to_old(self, offset: float):
        with self.engine._adapter_state_context():
            peft_model = getattr(self.engine.module, "_fsdp_wrapped_module", self.engine.module)
            with torch.no_grad():
                peft_model.set_adapter("default")
                source_params = [param.data.clone() for param in peft_model.parameters() if param.requires_grad]
                peft_model.set_adapter("old")
                target_params = [param.data for param in peft_model.parameters() if param.requires_grad]
                for source_param, target_param in zip(source_params, target_params, strict=True):
                    target_param.copy_(source_param + offset)
            return len(source_params)


def _rank0_params(worker_outputs) -> dict[str, torch.Tensor]:
    return worker_outputs[0]


def _lora_params_close(
    left: dict[str, torch.Tensor],
    right: dict[str, torch.Tensor],
    *,
    rtol: float = _LORA_RTOL,
    atol: float = _LORA_ATOL,
) -> None:
    assert left.keys() == right.keys()
    for name in sorted(left.keys()):
        assert torch.allclose(left[name].float(), right[name].float(), rtol=rtol, atol=atol), name


def _lora_params_differ(
    left: dict[str, torch.Tensor],
    right: dict[str, torch.Tensor],
    *,
    rtol: float = _LORA_RTOL,
    atol: float = _LORA_ATOL,
) -> None:
    assert left.keys() == right.keys()
    assert any(
        not torch.allclose(left[name].float(), right[name].float(), rtol=rtol, atol=atol) for name in left.keys()
    )


def _assert_ema_blend(
    target: dict[str, torch.Tensor],
    old: dict[str, torch.Tensor],
    source: dict[str, torch.Tensor],
    decay: float,
) -> None:
    assert target.keys() == old.keys() == source.keys()
    for name in sorted(target.keys()):
        expected = old[name].float() * decay + source[name].float() * (1.0 - decay)
        assert torch.allclose(target[name].float(), expected, rtol=_LORA_RTOL, atol=_LORA_ATOL), name


def _resolve_lora_test_device_count(strategy: str) -> int:
    """Validate the requested device count against LoRA sharding and SP requirements."""
    visible_gpus = get_torch_device().device_count()
    if os.environ.get("DEVICE_NAME") == "npu" or get_device_name() == "npu":
        try:
            device_count = int(os.environ.get("NUM_NPUS", os.environ.get("NUM_GPUS", str(visible_gpus))))
        except ValueError:
            pytest.fail("NUM_NPUS must be an integer.")
        if not 1 <= device_count <= visible_gpus:
            pytest.fail(f"Need 1 <= NUM_NPUS <= visible NPU count ({visible_gpus}), got {device_count}.")
    else:
        device_count = resolve_requested_num_gpus(default_num_gpus=max(2 if strategy == "fsdp2" else 1, visible_gpus))
    if strategy == "fsdp2" and device_count < 2:
        _skip_or_fail("FSDP2 LoRA adapter tests require at least 2 devices to exercise sharded summon/writeback.")
    if device_count > 1 and device_count % 2 != 0:
        _skip_or_fail(f"Need even device count for cp=2/fsdp_size=device_count test, got {device_count}")
    return device_count


def _init_lora_ray(tmp_dir: str) -> None:
    """Give each single-host NPU group a fresh store shared by its local ranks."""
    if os.environ.get("DEVICE_NAME") == "npu" and "DIST_INIT_METHOD" not in os.environ:
        ray.init(runtime_env={"env_vars": {"DIST_INIT_METHOD": f"file://{tmp_dir}/rendezvous"}})
    else:
        ray.init()


def _run_lora_adapter_switch_test(strategy: str) -> None:
    """Check adapter selection, parameter isolation and training under FSDP."""
    base_model_path = _require_model_path()
    device_count = _resolve_lora_test_device_count(strategy)

    tmp_dir = tempfile.mkdtemp(prefix="qwen_image_lora_fsdp_")
    try:
        _init_lora_ray(tmp_dir)
        sp_enabled = device_count > 1 and _diffusers_sp_supported()
        if sp_enabled:
            model_path = _create_sp_compatible_model(tmp_dir, base_model_path, num_attention_heads=2)
        else:
            model_path = base_model_path

        training_config, actor_config = create_training_config(
            model_type="diffusion_model",
            strategy=strategy,
            device_count=device_count,
            model=model_path,
            policy_state_adapters=("default", "old"),
        )

        ray_cls_with_init = RayClassWithInitArgs(cls=ray.remote(LoRAFSDPTestWorker), config=training_config)
        resource_pool = RayResourcePool(process_on_nodes=[device_count])
        wg = RayWorkerGroup(
            resource_pool=resource_pool, ray_cls_with_init=ray_cls_with_init, device_name=get_device_name()
        )
        wg.reset()

        topology = wg.report_fsdp_topology()
        assert topology[0]["strategy"] == strategy
        if strategy == "fsdp2":
            assert topology[0]["fsdp_version"] == 2
            assert topology[0]["world_size"] >= 2
            assert topology[0]["fsdp_size"] == device_count

        default_0 = _rank0_params(wg.collect_lora_params("default"))
        old_0 = _rank0_params(wg.collect_lora_params("old"))
        assert default_0
        assert old_0.keys() == default_0.keys()
        _lora_params_differ(default_0, old_0)

        loss_fn = partial(diffusion_loss, config=actor_config)
        wg.set_loss_fn(loss_fn)

        data_td = create_data_samples(device_count, training_config.model_config).to_tensordict()
        data_td = embeds_padding_2_no_padding(data_td)
        ppo_mini_batch_size = 4
        tu.assign_non_tensor(
            data_td,
            global_batch_size=ppo_mini_batch_size * device_count,
            mini_batch_size=ppo_mini_batch_size * device_count,
            epochs=actor_config.ppo_epochs,
            seed=42,
            dataloader_kwargs={"shuffle": actor_config.shuffle},
        )
        output = wg.train_mini_batch(data_td)
        assert "metrics" in output.get()

        filled = wg.fill_lora_adapter("default", base=_FILL_BASE, step=_FILL_STEP)
        assert filled[0] > 0

        default_1 = _rank0_params(wg.collect_lora_params("default"))
        old_1 = _rank0_params(wg.collect_lora_params("old"))
        _lora_params_differ(default_1, default_0, rtol=0, atol=0)
        _lora_params_differ(default_1, old_1)
        assert not torch.allclose(
            next(iter(default_1.values())).float(),
            next(iter(default_0.values())).float(),
            rtol=0,
            atol=0,
        ), f"{strategy} adapter writeback failed: collected default adapter unchanged after fill_lora_adapter"

        copied = wg.copy_default_to_old(offset=50.0)
        assert copied[0] > 0
        old_after_copy = _rank0_params(wg.collect_lora_params("old"))
        default_after_copy = _rank0_params(wg.collect_lora_params("default"))
        for name, old_tensor in old_after_copy.items():
            assert torch.allclose(
                old_tensor.float(),
                (default_after_copy[name].float() + 50.0),
                rtol=_LORA_RTOL,
                atol=_LORA_ATOL,
            ), f"{strategy} adapter copy failed for {name!r}"
    finally:
        ray.shutdown()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _run_copy_ema_adapter_test(strategy: str) -> None:
    """Check adapter copy and EMA values after a real distributed training update."""
    base_model_path = _require_model_path()
    device_count = _resolve_lora_test_device_count(strategy)

    tmp_dir = tempfile.mkdtemp(prefix="qwen_image_lora_fsdp_")
    try:
        _init_lora_ray(tmp_dir)
        sp_enabled = device_count > 1 and _diffusers_sp_supported()
        if sp_enabled:
            model_path = _create_sp_compatible_model(tmp_dir, base_model_path, num_attention_heads=2)
        else:
            model_path = base_model_path

        training_config, actor_config = create_training_config(
            model_type="diffusion_model",
            strategy=strategy,
            device_count=device_count,
            model=model_path,
            policy_state_adapters=("default", "old"),
        )

        ray_cls_with_init = RayClassWithInitArgs(cls=ray.remote(LoRAFSDPTestWorker), config=training_config)
        resource_pool = RayResourcePool(process_on_nodes=[device_count])
        wg = RayWorkerGroup(
            resource_pool=resource_pool, ray_cls_with_init=ray_cls_with_init, device_name=get_device_name()
        )
        wg.reset()

        default_0 = _rank0_params(wg.collect_lora_params("default"))
        old_0 = _rank0_params(wg.collect_lora_params("old"))
        assert default_0
        assert old_0.keys() == default_0.keys()
        _lora_params_differ(default_0, old_0)

        wg.copy_adapter(source="default", target="old")
        old_1 = _rank0_params(wg.collect_lora_params("old"))
        _lora_params_close(old_1, default_0)

        loss_fn = partial(diffusion_loss, config=actor_config)
        wg.set_loss_fn(loss_fn)

        data_td = create_data_samples(device_count, training_config.model_config).to_tensordict()
        data_td = embeds_padding_2_no_padding(data_td)
        ppo_mini_batch_size = 4
        tu.assign_non_tensor(
            data_td,
            global_batch_size=ppo_mini_batch_size * device_count,
            mini_batch_size=ppo_mini_batch_size * device_count,
            epochs=actor_config.ppo_epochs,
            seed=42,
            dataloader_kwargs={"shuffle": actor_config.shuffle},
        )
        output = wg.train_mini_batch(data_td)
        assert "metrics" in output.get()

        filled = wg.fill_lora_adapter("default", base=_FILL_BASE, step=_FILL_STEP)
        assert filled[0] > 0

        default_1 = _rank0_params(wg.collect_lora_params("default"))
        old_2 = _rank0_params(wg.collect_lora_params("old"))
        _lora_params_differ(default_1, default_0)
        _lora_params_close(old_2, old_1)

        wg.ema_update_adapter(source="default", target="old", decay=0.9)
        old_3 = _rank0_params(wg.collect_lora_params("old"))
        _assert_ema_blend(old_3, old_2, default_1, decay=0.9)
    finally:
        ray.shutdown()
        shutil.rmtree(tmp_dir, ignore_errors=True)


@pytest.mark.parametrize("strategy", ["fsdp", "fsdp2"])
def test_diffusers_fsdp_lora_adapter_switch(strategy):
    """Run the adapter-switch contract on the selected accelerator and FSDP strategy."""
    if not (is_cuda_available or is_npu_available):
        _skip_or_fail("A CUDA or Ascend NPU accelerator is required for FSDP LoRA adapter tests.")
    _run_lora_adapter_switch_test(strategy)


@pytest.mark.parametrize("strategy", ["fsdp", "fsdp2"])
def test_diffusers_fsdp_lora_adapter_copy_ema(strategy):
    """Run the adapter copy/EMA contract on the selected accelerator and FSDP strategy."""
    if not (is_cuda_available or is_npu_available):
        _skip_or_fail("A CUDA or Ascend NPU accelerator is required for FSDP LoRA adapter tests.")
    _run_copy_ema_adapter_test(strategy)
