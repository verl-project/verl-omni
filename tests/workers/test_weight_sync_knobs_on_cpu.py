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
"""Regression pin: weight-sync knobs must be derivable without a rollout role.

With ``actor_rollout_ref.separate=true`` the actor worker's role has no
"rollout", so nothing in the rollout-engine build branch runs for it — yet
``update_weights()`` (nccl / separate-async path) reads ``self.rollout_adapter``
and, with LoRA, ``self.lora_settings``. The v0 diffusion separate e2e crashed
with ``AttributeError: 'ActorRolloutRefWorker' object has no attribute
'rollout_adapter'`` when those knobs were initialized only under
``if "rollout" in self.role``. init_model now derives them for every role via
``_init_weight_sync_knobs``; this test pins that derivation, including the
omni-config defaults (no ``rollout_adapter`` field, no lora merge).
"""

import asyncio
from types import SimpleNamespace

import pytest
from omegaconf import DictConfig
from verl.checkpoint_engine import ColocatedCheckpointEngine

import verl_omni.workers.engine_workers as ew


def _bare_worker(rollout_cfg: dict):
    # The real worker's self.config.rollout is an OmegaConf DictConfig: the
    # knob derivation mixes attribute access (load_format) with .get(...), so
    # the fake must be a DictConfig too, not a SimpleNamespace.
    worker = object.__new__(ew.ActorRolloutRefWorker)
    worker.config = SimpleNamespace(rollout=DictConfig(rollout_cfg))
    return worker


def test_weight_sync_knobs_default_for_config_without_optional_fields():
    # Omni rollout config shape: no rollout_adapter / layered_summon keys.
    rollout_cfg = {"load_format": "safetensors"}
    model_config = SimpleNamespace(lora={})
    worker = _bare_worker(rollout_cfg)

    ew.ActorRolloutRefWorker._init_weight_sync_knobs(worker, model_config)

    assert worker.rollout_adapter == "default"
    assert worker.lora_settings.merge is False
    assert worker.lora_settings.enabled is False
    assert worker.layered_summon is False
    assert worker.base_sync_done is True
    assert worker._zmq_update_seq == 0


def test_weight_sync_knobs_read_diffusion_dual_adapter_and_lora_merge():
    rollout_cfg = {"load_format": "dummy_model_dt", "rollout_adapter": "adapter_b", "layered_summon": True}
    model_config = SimpleNamespace(lora={"merge": True})
    worker = _bare_worker(rollout_cfg)

    ew.ActorRolloutRefWorker._init_weight_sync_knobs(worker, model_config)

    assert worker.rollout_adapter == "adapter_b"
    assert worker.lora_settings.merge is True
    assert worker.layered_summon is True
    assert worker.base_sync_done is False  # dummy load_format skips base sync


def _mock_nvidia_cuda(monkeypatch) -> None:
    """Simulate an available NVIDIA CUDA runtime on CPU-only test runners."""
    monkeypatch.setattr(ew, "is_cuda_available", True)
    monkeypatch.setattr(ew.torch.version, "cuda", "12.4", raising=False)
    monkeypatch.setattr(ew.torch.version, "hip", None, raising=False)


def _engine_merge_worker(rollout_cfg: dict):
    """Build a worker configured with the colocated backend engine merge requires."""
    worker = _bare_worker({"checkpoint_engine": {"backend": "naive"}, **rollout_cfg})
    worker.actor = None
    return worker


def test_weight_sync_knobs_resolve_engine_merge(monkeypatch):
    """Valid engine-merge config resolves to adapter export with engine merge enabled."""
    _mock_nvidia_cuda(monkeypatch)
    worker = _engine_merge_worker({"load_format": "safetensors"})

    ew.ActorRolloutRefWorker._init_weight_sync_knobs(worker, SimpleNamespace(lora_rank=32, lora={"merge": "engine"}))

    assert worker.lora_settings.merge is False
    assert worker.lora_settings.engine_merge is True


def test_engine_merge_refuses_dummy_load_format(monkeypatch):
    """Dummy load format has no dense bootstrap and fails closed."""
    _mock_nvidia_cuda(monkeypatch)
    worker = _engine_merge_worker({"load_format": "dummy_model_dt"})

    with pytest.raises(ValueError, match="no dense bootstrap"):
        ew.ActorRolloutRefWorker._init_weight_sync_knobs(
            worker, SimpleNamespace(lora_rank=32, lora={"merge": "engine"})
        )


def test_engine_merge_refuses_separate_async_backend(monkeypatch):
    """Separate-async checkpoint backends fail closed: colocated sync only."""
    _mock_nvidia_cuda(monkeypatch)
    worker = _bare_worker({"load_format": "safetensors", "checkpoint_engine": {"backend": "nccl"}})
    worker.actor = None

    with pytest.raises(ValueError, match="colocated sync only"):
        ew.ActorRolloutRefWorker._init_weight_sync_knobs(
            worker, SimpleNamespace(lora_rank=32, lora={"merge": "engine"})
        )


def test_engine_merge_refuses_non_cuda_devices(monkeypatch):
    """CUDA-IPC handles require CUDA; other accelerators fail closed."""
    monkeypatch.setattr(ew, "is_cuda_available", False)
    worker = _engine_merge_worker({"load_format": "safetensors"})

    with pytest.raises(ValueError, match="requires CUDA"):
        ew.ActorRolloutRefWorker._init_weight_sync_knobs(
            worker, SimpleNamespace(lora_rank=32, lora={"merge": "engine"})
        )


def test_engine_merge_refuses_rocm_devices(monkeypatch):
    """ROCm/HIP reports torch.cuda.is_available()=True but is not NVIDIA CUDA and must fail closed."""
    monkeypatch.setattr(ew, "is_cuda_available", True)
    monkeypatch.setattr(ew.torch.version, "cuda", None, raising=False)
    monkeypatch.setattr(ew.torch.version, "hip", "6.2.41133", raising=False)
    worker = _engine_merge_worker({"load_format": "safetensors"})

    with pytest.raises(ValueError, match="requires CUDA"):
        ew.ActorRolloutRefWorker._init_weight_sync_knobs(
            worker, SimpleNamespace(lora_rank=32, lora={"merge": "engine"})
        )


def test_engine_merge_refuses_engines_that_read_raw_merge_keys(monkeypatch):
    """Actor engines that read raw merge keys fail closed to prevent silent full-weight export."""
    _mock_nvidia_cuda(monkeypatch)
    worker = _engine_merge_worker({"load_format": "safetensors"})
    worker.actor = SimpleNamespace(engine=object())

    with pytest.raises(ValueError, match="reads raw merge keys"):
        ew.ActorRolloutRefWorker._init_weight_sync_knobs(
            worker, SimpleNamespace(lora_rank=32, lora={"merge": "engine"})
        )


def test_update_weights_refuses_non_naive_mode_with_colocated_checkpoint_engine(monkeypatch):
    """Explicit non-naive mode with ColocatedCheckpointEngine raises ValueError instead of TypeError."""
    _mock_nvidia_cuda(monkeypatch)
    worker = _engine_merge_worker({"load_format": "safetensors"})
    ew.ActorRolloutRefWorker._init_weight_sync_knobs(worker, SimpleNamespace(lora_rank=0, lora={}))
    worker.checkpoint_engine = ColocatedCheckpointEngine(bucket_size=1 << 20)

    with pytest.raises(ValueError, match="ColocatedCheckpointEngine"):
        asyncio.run(ew.ActorRolloutRefWorker.update_weights(worker, global_steps=1, mode="nccl"))

    engine_merge_worker = _engine_merge_worker({"load_format": "safetensors"})
    ew.ActorRolloutRefWorker._init_weight_sync_knobs(
        engine_merge_worker, SimpleNamespace(lora_rank=32, lora={"merge": "engine"})
    )
    engine_merge_worker.checkpoint_engine = ColocatedCheckpointEngine(bucket_size=1 << 20)

    with pytest.raises(ValueError, match="colocated naive sync only"):
        asyncio.run(ew.ActorRolloutRefWorker.update_weights(engine_merge_worker, global_steps=1, mode="nccl"))
