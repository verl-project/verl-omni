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
"""Opt-in pretrained reward parity, reload and rank-loss checks on an isolated Ray cluster."""

import asyncio
import os
import tempfile
from pathlib import Path

import pytest
import ray
import torch
from hydra import compose, initialize_config_dir
from verl import DataProto
from verl.single_controller.ray import RayResourcePool

from tests.utils.gpu_test_topology import empty_gpu_cache, enabled_gpu_count
from verl_omni.reward_loop import reward_loop
from verl_omni.utils.reward_score import clipscore_reward, pickscore_reward
from verl_omni.utils.reward_score.image_preference_utils import to_rgb_image


class _Facade(reward_loop.OmniFSDPRewardLoopWorker):
    async def features(self, prompts, images):
        executor = next(iter(self.native_reward_executors.values()))
        return await executor.infer(prompts, images)


@pytest.mark.parametrize("resource", ["cpu", "accelerator"])
@pytest.mark.parametrize("adapter", ["clipscore", "pickscore"])
def test_pretrained_fsdp_reward(resource, adapter, monkeypatch):
    model_path = os.getenv(f"FSDP_{adapter.upper()}_MODEL")
    if not model_path:
        pytest.skip(f"Set FSDP_{adapter.upper()}_MODEL to a pretrained checkpoint")
    gpu = resource == "accelerator"
    count = enabled_gpu_count()
    if (gpu and count not in (2, 4)) or (not gpu and count):
        pytest.skip("Expose two or four GPUs for accelerator tests, or hide GPUs for CPU tests")
    groups = [[1, 0]] if count == 2 else [[3, 1], [0, 2]]
    prompts = ["cat", "dog", "cat", "a tree", "blue sky " * 90]
    pixels = torch.randint(
        256, (len(prompts), 3, 224, 224), dtype=torch.uint8, generator=torch.Generator().manual_seed(1)
    )
    images = [to_rgb_image(image) for image in pixels]
    device = "cuda:0" if gpu else "cpu"
    if adapter == "clipscore":
        module = "verl_omni.utils.reward_score.scorers.clipscore"
        executor, function = "CLIPScoreScorer", "compute_score_clipscore_batched"
        processor = model_path
        reference = clipscore_reward.CLIPScoreInferencer(device=device, model_path=model_path)
    else:
        module = "verl_omni.utils.reward_score.pickscore_reward"
        executor, function = "PickScoreNativeModel", "compute_score_pickscore_native"
        processor = os.environ["FSDP_PICKSCORE_PROCESSOR"]
        reference = pickscore_reward._PickScoreInferencer(
            device=device, model_path=model_path, processor_path=processor
        )
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            expected = reference.score(prompts, images).cpu()
            raw = {key: value.cpu() for key, value in reference.infer(prompts, images).items()}
    finally:
        torch.set_float32_matmul_precision(precision)
    numel = sum(parameter.numel() for parameter in reference.model.parameters())
    del reference
    empty_gpu_cache()
    data = DataProto.from_dict(
        tensors={"responses": pixels},
        non_tensors={
            "data_source": ["test"] * len(prompts),
            "reward_model": [{"ground_truth": prompt} for prompt in prompts],
            "media_kind": ["image"] * len(prompts),
        },
    )
    with initialize_config_dir(config_dir=str(Path("verl_omni/trainer/config").resolve()), version_base=None):
        cfg = compose(config_name="diffusion_trainer")
    cfg.actor_rollout_ref.model.tokenizer_path = processor
    cfg.reward.reward_model.enable = False
    cfg.reward.reward_model.enable_resource_pool = gpu
    cfg.reward.reward_model.n_gpus_per_node = count
    cfg.reward.reward_model.nnodes = 1
    cfg.reward.reward_manager.name = "MultiVisualRewardManager"
    cfg.reward.models = {
        adapter: {
            "backend": "native",
            "model_path": model_path,
            "placement": {"resource": resource, "replica_groups": groups},
            "executor": {
                "model": f"{module}:{executor}",
                "kwargs": {} if adapter == "clipscore" else {"processor_path": processor},
            },
            "fsdp": {"timeout": 240, "collective_timeout": 90},
        }
    }
    cfg.reward.reward_functions = {adapter: {"path": f"pkg://{module}", "name": function, "required": True}}
    monkeypatch.setattr(reward_loop, "OmniFSDPRewardLoopWorker", _Facade)
    assert not ray.is_initialized()
    ray.init(
        address="local",
        num_cpus=12,
        num_gpus=count,
        include_dashboard=False,
        object_store_memory=256 * 1024**2,
        _temp_dir=tempfile.mkdtemp(prefix="reward-"),
    )
    try:
        pool = RayResourcePool([count], max_colocate_count=1) if gpu else None
        manager = reward_loop.OmniRewardLoopManager(cfg, rm_resource_pool=pool)
        owner = manager.multi_reward_model_manager.models[adapter]
        try:
            asyncio.run(owner.wake_up())
            states = ray.get([rank.status.remote() for rank in owner.rank_workers], timeout=30)
            assert len(states) == 2 * len(groups)
            if gpu:
                assert {s["gpu_uuid"] for s in states} == {
                    str(torch.cuda.get_device_properties(i).uuid) for i in range(count)
                }
            for index in range(len(groups)):
                pair = states[2 * index : 2 * index + 2]
                assert [s["rank"] for s in pair] == [0, 1]
                assert all(s["all_parameters_sharded"] and s["device_type"] == ("cuda" if gpu else "cpu") for s in pair)
                assert sum(s["local_numel"] for s in pair) == numel
                rows = asyncio.run(owner.run_rpc("features", prompts, images, replica_index=index))
                for row_index, row in enumerate(rows):
                    assert row.keys() == raw.keys()
                    for key, value in row.items():
                        target = raw[key] if raw[key].ndim == 0 else raw[key][row_index]
                        torch.testing.assert_close(value, target, rtol=1e-4, atol=2e-5)
            for validate in (False, True):
                data.meta_info["validate"] = validate
                actual = manager.compute_rm_score(data).batch["rm_scores"].flatten()
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-5)
                assert not any(s["awake"] for s in ray.get([rank.status.remote() for rank in owner.rank_workers]))
            ray.kill(owner.rank_workers[-1], no_restart=True)
            with pytest.raises((ray.exceptions.RayError, ExceptionGroup)):
                manager.compute_rm_score(data)
            assert owner._closed
        finally:
            asyncio.run(owner.close())
        for actor in [*owner.rank_workers, *owner._workers]:
            with pytest.raises(ray.exceptions.ActorDiedError):
                ray.get(actor.__ray_ready__.remote(), timeout=10)
    finally:
        ray.shutdown()
