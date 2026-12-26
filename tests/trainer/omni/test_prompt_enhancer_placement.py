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
"""Exercise PE resource ownership and dispatch deadlines on a local Ray cluster."""

import os
import re
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import pytest
import ray
import transfer_queue as tq
from omegaconf import OmegaConf
from ray.util import placement_group_table
from transfer_queue.utils.common import ray_namespace
from verl.single_controller.ray.base import RayResourcePool
from verl.utils.device import get_device_name
from verl.utils.tensordict_utils import assign_non_tensor_data, assign_non_tensor_stack, get_tensordict
from verl.workers.rollout.llm_server import LLMServerClient

from verl_omni.agent_loop.prompt_enhancer_agent_loop import PromptEnhancerAgentLoopManager
from verl_omni.trainer.omni.ray_prompt_enhancer_trainer import (
    PromptEnhancerTrainerSync,
    _close_visual_rewards,
    _managed_services,
    _VisualRewards,
    validate_visual_rewards,
)


def test_trainer_releases_only_pe_placement_groups(recipe):
    with ray.init(address="local", num_cpus=3, num_gpus=0, include_dashboard=False):
        trainer = PromptEnhancerTrainerSync(recipe)
        trainer._init_resource_pool_mgr()
        manager = trainer.resource_pool_manager
        # Exercise the recipe's three pools with real CPU bundles on a GPU-free Ray runtime.
        for name, spec in manager.resource_pool_spec.items():
            manager.resource_pool_dict[name] = RayResourcePool(
                spec, use_gpu=False, max_colocate_count=1, name_prefix=name
            )
        (ar,) = manager.resource_pool_dict["global_pool"].get_placement_groups(device_name=get_device_name())
        try:
            (generator,), reward = trainer._place_services()
            (image,) = generator.pgs
            (score,) = reward.pgs
            assert len({group.id for group in (ar, image, score)}) == 3
            assert all(placement_group_table(group)["state"] == "CREATED" for group in (ar, image, score))
        finally:
            trainer.close()

        deadline = time.monotonic() + 10
        while any(placement_group_table(group).get("state", "REMOVED") != "REMOVED" for group in (image, score)):
            if time.monotonic() >= deadline:
                pytest.fail(f"PE service groups still allocated: {placement_group_table()}")
            time.sleep(0.05)
        assert placement_group_table(ar)["state"] == "CREATED"
        ray.get(ar.ready(), timeout=10)


@pytest.fixture(scope="module")
def pe_command():
    # Exercise the trainer entry point independently of any example launcher.
    return [
        sys.executable,
        "-m",
        "verl_omni.trainer.main_omni",
        "--config-name",
        "prompt_enhancer",
        "actor_rollout_ref.rollout.agent.num_workers=1",
        "prompt_enhancer.batch_timeout=2",
        "+reward.models.clipscore.backend=native",
        "+reward.models.clipscore.offload=false",
        "+reward.models.clipscore.placement.devices=[0]",
        "+reward.models.clipscore.executor.model=verl_omni.utils.reward_score.scorers.clipscore:CLIPScoreScorer",
        "+reward.reward_functions.clipscore.path=pkg://verl_omni.utils.reward_score.scorers.clipscore",
        "+reward.reward_functions.clipscore.name=compute_score_clipscore_batched",
        "+reward.reward_functions.clipscore.model=clipscore",
        "+reward.reward_functions.clipscore.required=true",
        "+reward.reward_functions.clipscore.weight=1.0",
    ]


@pytest.fixture(scope="module")
def recipe(pe_command):
    root = Path(__file__).resolve().parents[3]
    output = subprocess.check_output([*pe_command, "--cfg", "job", "--resolve"], cwd=root, text=True)
    return OmegaConf.create(output)


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("reward.reward_manager.name", "MultiAudioRewardManager"),
        ("reward.custom_reward_function.path", "pkg://verl_omni.utils.reward_score.jpeg_compressibility"),
    ],
)
def test_pe_checks_visual_reward_inputs_before_placement(recipe, option, value):
    config = recipe.copy()
    OmegaConf.update(config, option, value)
    with pytest.raises(ValueError, match=re.escape(option)):
        validate_visual_rewards(config)


@pytest.fixture
def prompts():
    root = Path(__file__).resolve().parents[3]
    source, caption = re.search(
        r'<img src="(docs/assets/arch.png)" alt="([^"]+)"', (root / "README.md").read_text(encoding="utf-8")
    ).groups()
    return get_tensordict(
        {
            "uid": [str(uuid4())],
            "data_source": [source],
            "reward_model": [{"ground_truth": caption}],
            "raw_prompt": [[{"role": "user", "content": caption}]],
        }
    )


def test_second_pe_job_preserves_live_transfer_queue(recipe, prompts, tmp_path, pe_command):
    root = Path(__file__).resolve().parents[3]
    with ray.init(address="local", num_cpus=4, num_gpus=0, include_dashboard=False) as runtime:
        queue = recipe.transfer_queue.copy()
        queue.backend.SimpleStorage.num_data_storage_units = 1
        try:
            tq.init(queue)
            controller = ray.get_actor("TransferQueueController", namespace=ray_namespace())
            keys = list(prompts["uid"])
            tq.kv_batch_put(keys=keys, partition_id="train", fields=prompts)
            # Launch a separate driver so the two jobs share only the Ray cluster.
            other = subprocess.run(
                [
                    *pe_command,
                    f"++ray_kwargs.ray_init.address={runtime.address_info['gcs_address']}",
                    f"hydra.run.dir={tmp_path}",
                ],
                env={**os.environ, "HF_HUB_OFFLINE": "1"},
                cwd=root,
                capture_output=True,
                text=True,
                timeout=180,
            )
            ray.get(controller.__ray_ready__.remote(), timeout=10)
            saved = tq.kv_batch_get(keys=keys, partition_id="train")
            assert saved[0]["reward_model"] == prompts[0]["reward_model"]
            tq.kv_batch_put(keys=keys, partition_id="val", fields=prompts)
            assert tq.kv_batch_get(keys=keys, partition_id="val")[0]["raw_prompt"] == prompts[0]["raw_prompt"]
            assert other.returncode != 0
            assert "PE requires its own TransferQueue controller" in other.stderr, other.stderr
        finally:
            tq.close()


def test_sampling_deadline_releases_unscheduled_workers(recipe, prompts):
    # The manager must enforce its deadline even when Ray cannot schedule the worker.
    with ray.init(address="local", num_cpus=1, num_gpus=0, include_dashboard=False):
        occupied = RayResourcePool([1], use_gpu=False, max_colocate_count=1)
        occupied.get_placement_groups(device_name=get_device_name())
        manager = PromptEnhancerAgentLoopManager.create(config=recipe, llm_client=LLMServerClient(recipe))
        (worker,) = manager.agent_loop_workers
        try:
            # NonTensorStack cannot be sliced to zero rows directly.
            empty = prompts.empty(batch_size=[0])
            for key, column in prompts.to_dict().items():
                assign_non_tensor_data(empty, key, column[:0])
            assert len(empty) == 0
            manager.generate_sequences(empty)
            assert manager.pop_metrics("train") == {}
            other = prompts.clone()
            assign_non_tensor_stack(other, "agent_name", ["single_turn_agent"])
            with pytest.raises(ValueError, match="agent_name"):
                manager.generate_sequences(other)
            assign_non_tensor_data(prompts, "agent_name", recipe.actor_rollout_ref.rollout.agent.default_agent_loop)
            with pytest.raises(TimeoutError, match="PE train dispatch") as expired:
                manager.generate_sequences(prompts)
            assert isinstance(expired.value.__cause__, ray.exceptions.GetTimeoutError)
            with pytest.raises(ray.exceptions.RayActorError):
                ray.get(worker.__ray_ready__.remote(), timeout=10)
        finally:
            manager.close()


def test_shutdown_releases_sampling_and_unavailable_reward_workers(recipe, caplog):
    config = recipe.copy()
    config.prompt_enhancer.startup_timeout = config.prompt_enhancer.batch_timeout
    config.reward.reward_model.enable_resource_pool = False
    config.reward.models.clipscore.placement = {"resource": "cpu", "num_replicas": 2}
    validate_visual_rewards(config)
    with ray.init(address="local", num_cpus=1, num_gpus=0, include_dashboard=False):
        occupied = RayResourcePool([1], use_gpu=False, max_colocate_count=1)
        occupied.get_placement_groups(device_name=get_device_name())
        with caplog.at_level("WARNING", logger=_close_visual_rewards.__module__), _managed_services() as cleanup:
            trainer = PromptEnhancerTrainerSync(config)
            cleanup.callback(trainer.close)
            rewards = _VisualRewards(config, None, trainer._services)
            trainer._services.callback(_close_visual_rewards, rewards, config.prompt_enhancer.startup_timeout)
            dead, pending = rewards.reward_loop_worker_handles
            manager = PromptEnhancerAgentLoopManager.create(
                config=config,
                llm_client=LLMServerClient(config),
                reward_loop_worker_handles=rewards.reward_loop_worker_handles,
            )
            cleanup.callback(manager.close)
            (sampler,) = manager.agent_loop_workers
            ray.kill(dead)
            with pytest.raises(ray.exceptions.ActorDiedError):
                ray.get(dead.__ray_ready__.remote(), timeout=10)

        for worker in (sampler, pending):
            with pytest.raises(ray.exceptions.ActorDiedError):
                ray.get(worker.__ray_ready__.remote(), timeout=10)
        assert "ActorDiedError" in caplog.text
        assert "GetTimeoutError" in caplog.text
