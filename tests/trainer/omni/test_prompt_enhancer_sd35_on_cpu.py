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
"""Exercise the shipped PE recipe and its image interfaces without model downloads."""

import base64
import os
import re
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import pytest
from omegaconf import OmegaConf
from PIL import Image
from verl.experimental.agent_loop.agent_loop import _agent_loop_registry
from verl.single_controller.ray.base import RayResourcePool
from verl.trainer.ppo.reward import resolve_reward_manager_cls
from verl.trainer.ppo.utils import Role, need_critic, need_reference_policy
from verl.trainer.ppo.v1 import PPOTrainerSync, get_trainer_cls
from verl.utils.config import omega_conf_to_dataclass, validate_config
from verl.utils.import_utils import load_class_from_fqn

from verl_omni.trainer.main_omni import validate_omni_config
from verl_omni.utils.config import resolve_lora_config
from verl_omni.workers.config.reward import reward_role_required, validate_reward_model_terms

ROOT = Path(__file__).resolve().parents[3]


def _resolve_launcher(launcher, *overrides):
    env = os.environ.copy()
    for name in ("DATA_DIR", "AR_MODEL", "GENERATOR_MODEL", "PICKSCORE_MODEL"):
        env.pop(name, None)
    env.setdefault("HOME", str(ROOT))
    env["PYTHON"] = sys.executable
    output = subprocess.check_output(
        ["bash", str(launcher), *overrides, "--cfg", "job", "--resolve"],
        cwd=ROOT,
        env=env,
        text=True,
    )
    return OmegaConf.create(output)


@pytest.fixture(scope="module")
def recipe():
    return _resolve_launcher(ROOT / "examples/grpo_trainer/prompt_enhancer/run_sd35.sh")


def test_sd35_recipe_defaults(recipe):
    model = recipe.actor_rollout_ref.model
    lora = resolve_lora_config(model)
    data_dir = Path(os.environ.get("HOME", ROOT)) / "data/r2i_bench/qwen_image"
    assert recipe.data.train_files == str(data_dir / "train.parquet")
    assert recipe.data.val_files == str(data_dir / "test.parquet")
    assert model.path == "Qwen/Qwen3-VL-4B-Instruct"
    assert (lora.rank, lora.alpha, lora.merge) == (16, 32, False)
    assert model.target_modules == "all-linear"
    assert model.exclude_modules == ".*visual.*"
    assert recipe.actor_rollout_ref.rollout.load_format == "auto"
    assert recipe.generator.model.path == "stabilityai/stable-diffusion-3.5-medium"
    sampling = recipe.generator.sampling
    assert (sampling.size, sampling.num_inference_steps, sampling.guidance_scale) == ("1024x1024", 28, 7.0)
    assert recipe.reward.models.pickscore.model_path == "yuvalkirstain/PickScore_v1"
    assert recipe.trainer.default_local_dir == "checkpoints/prompt_enhancer/qwen3_vl_4b_sd35_pickscore"


def test_two_gpu_smoke_config_and_entrypoints(monkeypatch):
    from verl_omni.trainer.omni.ray_prompt_enhancer_trainer import PromptEnhancerTrainerSync, validate_visual_rewards

    e2e = ROOT / "tests/special_e2e"
    config = _resolve_launcher(
        e2e / "run_prompt_enhancer_sd35_smoke.sh", "reward.reward_model.enable_resource_pool=false"
    )
    assert re.fullmatch(r"smoke_[0-9a-f]{32}", config.trainer.experiment_name)
    assert config.trainer.resume_mode == "disable"
    assert config.trainer.total_training_steps == 2 and config.trainer.test_freq == 1
    assert config.trainer.val_before_train and config.data.val_max_samples == 1
    assert config.data.train_batch_size == config.actor_rollout_ref.actor.ppo_mini_batch_size == 2
    sampling = config.generator.sampling
    assert (sampling.size, sampling.num_inference_steps) == ("384x384", 12)
    rollout = config.actor_rollout_ref.rollout
    assert sampling.seed == rollout.seed
    assert rollout.load_format == "auto"
    assert config.ray_kwargs.ray_init.runtime_env.py_modules == [str(e2e / "pe_smoke")]
    monkeypatch.syspath_prepend(str(e2e))
    import pe_smoke
    from pe_smoke.adapter import PromptEnhancerSmokeExtension

    assert load_class_from_fqn(config.trainer.task_runner_class) is pe_smoke.SmokeTaskRunner
    assert load_class_from_fqn(rollout.agent.agent_loop_manager_class) is pe_smoke.SmokeAgentLoopManager
    assert load_class_from_fqn(rollout.engine_kwargs.vllm.worker_extension_cls) is PromptEnhancerSmokeExtension
    validate_visual_rewards(config)
    assert reward_role_required(config)
    trainer = PromptEnhancerTrainerSync(config)
    trainer._init_resource_pool_mgr()
    assert trainer.resource_pool_manager.resource_pool_spec == {"global_pool": [1], "generator_pool_0": [1]}
    assert trainer.mapping[Role.RewardModel] == "global_pool"


@pytest.mark.parametrize(
    ("option", "value"),
    [("offload", True), ("offload", None), ("dispatch_batch_size", 1)],
)
def test_recipe_requires_resident_per_image_scoring(recipe, option, value):
    from verl_omni.trainer.omni.ray_prompt_enhancer_trainer import validate_visual_rewards

    config = recipe.copy()
    config.reward.models.pickscore[option] = value
    with pytest.raises(ValueError, match=rf"reward\.models\.pickscore\.{option}"):
        validate_visual_rewards(config)


def test_recipe_selects_sync_grpo_and_independent_generator(recipe):
    validate_omni_config(recipe)
    validate_config(recipe, use_reference_policy=need_reference_policy(recipe), use_critic=need_critic(recipe))
    validate_reward_model_terms(recipe)
    runner = load_class_from_fqn(recipe.trainer.task_runner_class)
    agent = recipe.actor_rollout_ref.rollout.agent
    manager = load_class_from_fqn(agent.agent_loop_manager_class)
    loop = load_class_from_fqn(_agent_loop_registry[agent.default_agent_loop]["_target_"])

    from verl_omni.agent_loop.prompt_enhancer_agent_loop import PromptEnhancerAgentLoop, PromptEnhancerAgentLoopManager
    from verl_omni.trainer.omni.ray_prompt_enhancer_trainer import (
        PromptEnhancerTaskRunner,
        PromptEnhancerTrainerSync,
        _FrozenGeneratorManager,
        validate_generator_config,
        validate_visual_rewards,
    )
    from verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server import vLLMOmniReplica

    validate_generator_config(recipe)
    validate_visual_rewards(recipe)
    assert runner is PromptEnhancerTaskRunner
    assert manager is PromptEnhancerAgentLoopManager
    assert loop is PromptEnhancerAgentLoop
    assert get_trainer_cls(recipe.trainer.v1.trainer_mode) is PPOTrainerSync
    assert recipe.algorithm.adv_estimator == "grpo"
    assert recipe.actor_rollout_ref.rollout.name == "vllm"
    assert recipe.reward.num_workers == 0 and reward_role_required(recipe)
    trainer = PromptEnhancerTrainerSync(recipe)
    trainer._init_resource_pool_mgr()
    assert isinstance(trainer, PPOTrainerSync)
    assert trainer.trainer_mode == "sync"
    # The shipped single-replica recipe dedicates one GPU to each of AR, image generation and scoring.
    assert trainer._get_n_gpus_for_throughput() == 3
    pools = trainer.resource_pool_manager.resource_pool_spec
    assert pools == {"global_pool": [1], "generator_pool_0": [1], "reward_pool": [1]}
    assert "generator_pool_0" not in trainer.mapping.values()
    with ExitStack() as services:
        generator_pool = RayResourcePool(pools["generator_pool_0"])
        servers = _FrozenGeneratorManager(recipe.generator, [generator_pool], services, grace=10)
        replica = servers.rollout_replica_class(
            replica_rank=0,
            config=servers.rollout_config,
            model_config=servers.model_config,
            gpus_per_node=servers.rollout_config.n_gpus_per_node,
        )
        assert isinstance(replica, vLLMOmniReplica)
    assert servers.model_config.algorithm == "inference"
    rollout = omega_conf_to_dataclass(servers.rollout_config)
    assert rollout.serve_native_images
    assert not rollout.enable_sleep_mode


@pytest.mark.asyncio
async def test_visual_reward_preserves_original_caption_and_pixels(recipe):
    from verl_omni.agent_loop.prompt_enhancer_agent_loop import _decode_image, _visual_request
    from verl_omni.utils.reward_score.scorers.pickscore import PickScoreScorer

    # Use an actual bundled image and its published caption as the independent reference.
    source, caption = re.search(
        r'<img src="(docs/assets/arch.png)" alt="([^"]+)"', (ROOT / "README.md").read_text(encoding="utf-8")
    ).groups()
    path = ROOT / source
    pixels = _decode_image(base64.b64encode(path.read_bytes()).decode("ascii"))
    sample = {"data_source": source, "reward_model": {"ground_truth": caption}, "extra_info": {"image_path": source}}
    request = _visual_request(pixels, sample)
    manager = resolve_reward_manager_cls(recipe)(recipe, tokenizer=None, compute_score=None)
    inputs = await manager._build_reward_kwargs(request[0])
    assert inputs["extra_info"]["image_path"] == source
    prompt, _, image = PickScoreScorer()._prepare_request(inputs)
    assert prompt == caption
    with Image.open(path) as original:
        assert image.size == original.size
        assert image.tobytes() == original.convert("RGB").tobytes()
