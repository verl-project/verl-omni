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

"""Capture the Qwen3-Omni NExT-QA VeOmni NPU launcher without training dependencies."""

import os
import subprocess
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.override_parser.overrides_parser import OverridesParser
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_veomni_npu_nextqa_v1.sh"

_STRIPPED_ENV_VARS = (
    "N_GPUS_PER_NODE",
    "NNODES",
    "ROLLOUT_TP",
    "ACTOR_EP",
    "TRAIN_BATCH_SIZE",
    "VAL_BATCH_SIZE",
    "ROLLOUT_N",
    "TOTAL_TRAINING_STEPS",
    "LEARNING_RATE",
    "EXPERIMENT_NAME",
    "OUTPUT_DIR",
    "MODEL_PATH",
    "TRAIN_FILE",
    "VAL_FILE",
    "ROLLOUT_MEMORY_FRACTION",
    "ROLLOUT_MAX_NUM_SEQS",
    "MULTI_STREAM_MEMORY_REUSE",
    "VERL_USE_EXTERNAL_MODULES",
    "RUN_TIME",
    "LOG_FILE",
)


def _launch(tmp_path, extra=(), env_overrides=None, exit_code=0):
    log = tmp_path / "logs" / "nextqa-veomni.log"
    env = {key: value for key, value in os.environ.items() if key not in _STRIPPED_ENV_VARS}
    env["LOG_FILE"] = log.as_posix()
    env["STUB_EXIT"] = str(exit_code)
    if env_overrides:
        env.update(env_overrides)
    command = 'python3() { printf "%s\\0" "$@"; return "$STUB_EXIT"; }; export -f python3; bash "$@"'
    result = subprocess.run(
        [os.environ.get("BASH_EXECUTABLE", "bash"), "-c", command, "capture", LAUNCHER.as_posix(), *extra],
        cwd=ROOT,
        env=env,
        capture_output=True,
    )
    if result.returncode == 0 or exit_code:
        assert result.stdout == log.read_bytes()
    return result


def _argv(result):
    assert result.returncode == 0, result.stderr.decode()
    argv = result.stdout.decode().rstrip("\0").split("\0")
    assert argv[:2] == ["-m", "verl_omni.trainer.main_omni"]
    return argv[2:]


def _values(result):
    return {item.key_or_group: item.value() for item in OverridesParser.create().parse_overrides(_argv(result))}


def test_veomni_launcher_defaults_and_settings(tmp_path):
    veomni = _values(_launch(tmp_path))
    assert veomni["model_engine"] == "veomni"
    assert veomni["actor_rollout_ref.actor._target_"] == "verl_omni.workers.config.omni.OmniVeOmniActorConfig"
    assert veomni["data.custom_cls.name"] == "NextQARLHFDataset"
    assert veomni["data.train_batch_size"] == 32
    assert veomni["data.val_batch_size"] == 128
    assert veomni["data.filter_overlong_prompts_workers"] == 32
    assert veomni["actor_rollout_ref.rollout.max_num_seqs"] == 4
    assert veomni["actor_rollout_ref.rollout.tensor_model_parallel_size"] == 4
    assert veomni["actor_rollout_ref.rollout.agent.num_workers"] == 4
    assert veomni["actor_rollout_ref.rollout.n"] == 8
    assert veomni["actor_rollout_ref.actor.optim.lr"] == 1e-6
    assert veomni["actor_rollout_ref.actor.use_dynamic_bsz"] is True
    assert veomni["actor_rollout_ref.actor.ppo_max_token_len_per_gpu"] == 12288
    assert veomni["actor_rollout_ref.rollout.log_prob_use_dynamic_bsz"] is True
    assert veomni["actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu"] == 16384
    assert veomni["actor_rollout_ref.ref.log_prob_use_dynamic_bsz"] is True
    assert veomni["actor_rollout_ref.ref.log_prob_max_token_len_per_gpu"] == 16384
    assert "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu" not in veomni
    assert "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu" not in veomni
    assert veomni["actor_rollout_ref.actor.veomni.expert_parallel_size"] == 1
    assert veomni["actor_rollout_ref.actor.veomni.attn_implementation"] == "flash_attention_2"
    assert veomni["actor_rollout_ref.actor.veomni.moe_implementation"] == "fused_npu"
    assert veomni["actor_rollout_ref.actor.veomni.cross_entropy_loss_implementation"] == "chunk_loss"
    assert veomni["actor_rollout_ref.actor.veomni.rms_norm_implementation"] == "torch_npu"
    assert veomni["actor_rollout_ref.actor.veomni.gated_mlp_implementation"] == "eager"
    assert veomni["actor_rollout_ref.actor.veomni.rotary_pos_emb_implementation"] == "torch_npu"
    assert veomni["actor_rollout_ref.actor.veomni.rotary_pos_emb_vision_implementation"] == "torch_npu"
    assert "actor_rollout_ref.actor.veomni.swiglu_mlp_implementation" not in veomni
    assert veomni["actor_rollout_ref.rollout.engine_kwargs.vllm_omni.compilation_config.cudagraph_mode"] == "PIECEWISE"
    assert veomni["actor_rollout_ref.rollout.engine_kwargs.vllm_omni.additional_config.weight_nz_mode"] == 0
    assert veomni["actor_rollout_ref.model.override_config.freeze_vision_tower"] is False
    assert veomni["actor_rollout_ref.model.override_config.freeze_audio_tower"] is False
    assert not any("fsdp_config" in key for key in veomni)
    assert not any(key.endswith(".veomni.model_dtype") for key in veomni)
    assert "actor_rollout_ref.model.override_config.attn_implementation" not in veomni
    assert "actor_rollout_ref.actor.freeze_vision_tower" not in veomni
    assert not any("VLLM_ASCEND_ENABLE_NZ" in key for key in veomni)
    env = {key: value for key, value in veomni.items() if ".env_vars." in key}
    assert all(isinstance(value, str) for value in env.values())


def test_veomni_launcher_quoting_overrides_and_exit_propagation(tmp_path):
    result = _launch(
        tmp_path,
        extra=("data.max_prompt_length=2048",),
        env_overrides={
            "MODEL_PATH": "/models/path with spaces",
            "TRAIN_FILE": "/data/train with spaces.parquet",
        },
    )
    values = _values(result)
    assert values["actor_rollout_ref.model.path"] == "/models/path with spaces"
    assert values["data.train_files"] == "/data/train with spaces.parquet"
    assert values["data.max_prompt_length"] == 2048

    failed = _launch(tmp_path, exit_code=37)
    assert failed.returncode == 37


def test_veomni_launcher_preserves_preset_external_modules(tmp_path):
    log = tmp_path / "env.log"
    env = {key: value for key, value in os.environ.items() if key not in _STRIPPED_ENV_VARS}
    env["LOG_FILE"] = log.as_posix()
    env["VERL_USE_EXTERNAL_MODULES"] = "verl_hardware_plugin"
    command = 'python3() { printf "%s" "$VERL_USE_EXTERNAL_MODULES"; }; export -f python3; bash "$@"'
    result = subprocess.run(
        [os.environ.get("BASH_EXECUTABLE", "bash"), "-c", command, "capture", LAUNCHER.as_posix()],
        cwd=ROOT,
        env=env,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr.decode()
    assert result.stdout.decode() == "verl_hardware_plugin,verl_omni"


def test_veomni_launcher_rejects_invalid_ep_before_training(tmp_path):
    result = _launch(tmp_path, env_overrides={"ACTOR_EP": "3"})
    assert result.returncode == 2
    assert not result.stdout


def test_veomni_launcher_composes_with_production_yaml(tmp_path, monkeypatch):
    monkeypatch.delenv("VERL_USE_EXTERNAL_MODULES", raising=False)
    overrides = _argv(_launch(tmp_path))
    with initialize_config_dir(config_dir=str(ROOT / "verl_omni/trainer/config"), version_base=None):
        config = compose(config_name="omni_trainer", overrides=overrides)
    assert config.actor_rollout_ref.actor.strategy == "veomni"
    assert "fsdp_config" not in config.actor_rollout_ref.actor
    assert config.actor_rollout_ref.ref.veomni.moe_implementation == "fused_npu"
    assert config.actor_rollout_ref.ref.veomni.cross_entropy_loss_implementation == "chunk_loss"
    assert config.actor_rollout_ref.ref.veomni.rms_norm_implementation == "torch_npu"
    assert config.actor_rollout_ref.ref.veomni.gated_mlp_implementation == "eager"
    assert config.actor_rollout_ref.ref.veomni.rotary_pos_emb_implementation == "torch_npu"
    assert config.actor_rollout_ref.ref.veomni.rotary_pos_emb_vision_implementation == "torch_npu"
    env = OmegaConf.to_container(config.ray_kwargs.ray_init.runtime_env.env_vars, resolve=True)
    assert env["VERL_USE_EXTERNAL_MODULES"] == "verl_omni"
    assert env["MULTI_STREAM_MEMORY_REUSE"] == "2"
    assert all(isinstance(value, str) for value in env.values())
    assert config.data.val_batch_size == 128
    assert config.data.filter_overlong_prompts_workers == 32
    assert config.actor_rollout_ref.rollout.max_num_seqs == 4
    assert config.actor_rollout_ref.actor.use_dynamic_bsz is True
    assert config.actor_rollout_ref.actor.ppo_max_token_len_per_gpu == 12288
    assert config.actor_rollout_ref.rollout.log_prob_use_dynamic_bsz is True
    assert config.actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu == 16384
    assert config.actor_rollout_ref.actor.optim.lr == 1e-6
    assert config.actor_rollout_ref.actor.optim.weight_decay == 0.01


def test_veomni_launcher_instantiates_engine_configs(tmp_path):
    from verl.utils.misc.config import omega_conf_to_dataclass

    overrides = _argv(_launch(tmp_path))
    with initialize_config_dir(config_dir=str(ROOT / "verl_omni/trainer/config"), version_base=None):
        config = compose(config_name="omni_trainer", overrides=overrides)
    actor = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
    assert actor.strategy == "veomni"
    assert actor.trainer_type == "policy_gradient"
    for role in ("actor", "ref"):
        engine = omega_conf_to_dataclass(config.actor_rollout_ref[role].veomni)
        assert engine.strategy == "veomni"
        assert engine.mixed_precision is True
        assert engine.moe_implementation == "fused_npu"
