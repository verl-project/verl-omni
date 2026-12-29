# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Catch FSDP dispatch and stale V0 config keys before allocating Megatron GPUs."""

import inspect
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.config import McoreActorConfig, McoreEngineConfig

from verl_omni.trainer.omni.ray_omni_trainer_separate_async import OmniPPOTrainerSeparateAsync

REPO_ROOT = Path(__file__).parents[3]
LAUNCHER = REPO_ROOT / "examples/gspo_trainer/qwen3_omni/run_qwen3_omni_megatron_audiomcq_separate_async.sh"


@pytest.fixture(scope="module")
def public_recipe_config(tmp_path_factory):
    output_dir = tmp_path_factory.mktemp("audiomcq-config") / "artifacts"
    env = os.environ.copy()
    env.pop("VERL_USE_EXTERNAL_MODULES", None)  # the default case is asserted below
    env.update(
        {
            "AUDIO_MCQ_CONFIG_ONLY": "1",
            "MODEL_PATH": "/tmp/model",
            "OUTPUT_DIR": str(output_dir),
            "PYTHON": sys.executable,
            "TRAIN_FILE": "/tmp/train.parquet",
            "VAL_FILE": "/tmp/validation.parquet",
        }
    )
    # The real Hydra entry point may take over a minute to import on CPU CI.
    # Own the entire process group so a timeout cannot orphan shell/tee children.
    process = subprocess.Popen(
        ["bash", str(LAUNCHER)],
        cwd=REPO_ROOT,
        env=env,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=180)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            stdout, stderr = process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
        pytest.fail(f"AudioMCQ config-only launcher timed out; stdout={stdout[-2000:]}, stderr={stderr[-2000:]}")
    assert process.returncode == 0, f"AudioMCQ config-only launcher failed: {stderr[-2000:]}"
    [config_path] = output_dir.glob("run.*/config.yaml")
    return config_path


def test_public_recipe_selects_megatron_and_v1_separate_async(public_recipe_config):
    config = OmegaConf.load(public_recipe_config)
    command = (public_recipe_config.parent / "command.txt").read_text()
    assert "--config-name omni_megatron_trainer" in command
    assert "audiomcq_megatron_separate_async" not in command
    actor = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
    assert isinstance(actor, McoreActorConfig)
    assert isinstance(actor.engine, McoreEngineConfig)
    assert actor.engine.tensor_model_parallel_size == 4
    assert actor.engine.expert_model_parallel_size == 4
    assert actor.engine.expert_tensor_parallel_size == 1
    assert actor.engine.pipeline_model_parallel_size == 1
    transformer_config = actor.engine.override_transformer_config
    assert transformer_config["gradient_accumulation_fusion"] is False
    assert transformer_config["freeze_language_model"] is False
    assert transformer_config["freeze_vision_model"] is True
    assert transformer_config["freeze_audio_model"] is True
    assert config.actor_rollout_ref.ref.megatron.override_transformer_config.gradient_accumulation_fusion is False
    assert config.actor_rollout_ref.model.model_type == "omni_model"
    assert config.actor_rollout_ref.model.use_remove_padding
    assert actor.engine.use_remove_padding
    assert not actor.use_dynamic_bsz
    assert not config.actor_rollout_ref.ref.log_prob_use_dynamic_bsz
    assert not config.actor_rollout_ref.rollout.log_prob_use_dynamic_bsz
    assert config.actor_rollout_ref.model.lora_rank == 0
    assert config.actor_rollout_ref.model.lora.rank == 0
    assert config.actor_rollout_ref.rollout.engine_kwargs.vllm_omni.limit_mm_per_prompt == {
        "audio": 1,
        "image": 1,
        "video": 0,
    }
    assert config.actor_rollout_ref.rollout.nnodes == 4
    assert config.actor_rollout_ref.rollout.n_gpus_per_node == 4
    assert config.actor_rollout_ref.rollout.tensor_model_parallel_size == 4
    assert config.actor_rollout_ref.rollout.n == 8
    assert config.trainer.v1.trainer_mode == "omni_separate_async"
    assert config.trainer.nnodes == 4
    assert config.trainer.n_gpus_per_node == 4
    assert config.trainer.total_training_steps == 150
    assert config.trainer.test_freq == 10
    assert config.reward.custom_reward_function.path == "pkg://verl_omni.utils.reward_score.audio_mcq"
    assert config.reward.custom_reward_function.name == "compute_score"
    trainer = OmniPPOTrainerSeparateAsync(config)
    assert trainer.parameter_sync_step == 1
    assert config.data.train_batch_size == trainer.parameter_sync_step * actor.ppo_mini_batch_size
    assert not config.algorithm.rollout_correction.bypass_mode
    env = OmegaConf.to_container(config.ray_kwargs.ray_init.runtime_env.env_vars, resolve=True)
    assert env["TENSORBOARD_DIR"] == str(public_recipe_config.parent / "tensorboard")
    assert env["VERL_USE_EXTERNAL_MODULES"] == "verl_omni"
    assert all(isinstance(value, str) for value in env.values())


def test_megatron_worker_initialization_selects_ppo_loss(monkeypatch, public_recipe_config):
    import verl_omni.workers.engine_workers as workers

    config = OmegaConf.load(public_recipe_config)
    worker = object.__new__(workers.ActorRolloutRefWorker)
    worker.config = config.actor_rollout_ref
    worker.role = "actor"
    worker.distillation_enabled = False
    model_config = OmegaConf.create({"model_type": "omni_model", "use_remove_padding": True})
    original_convert = workers.omega_conf_to_dataclass
    monkeypatch.setattr(
        workers,
        "omega_conf_to_dataclass",
        lambda value: model_config if value is worker.config.model else original_convert(value),
    )

    class EngineBoundaryReached(Exception):
        pass

    def build_engine(config):
        assert isinstance(config.engine_config, McoreEngineConfig)
        assert config.model_type == "omni_model"
        raise EngineBoundaryReached

    monkeypatch.setattr(workers, "TrainingWorker", build_engine)
    with pytest.raises(EngineBoundaryReached):
        inspect.unwrap(workers.ActorRolloutRefWorker.init_model)(worker)
    assert worker.loss_fn.func is workers.ppo_loss
    assert model_config.trainer_type == "policy_gradient"
