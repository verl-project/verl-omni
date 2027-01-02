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
"""Configuration coverage for the LTX-2.3 AR-only V1 recipe."""

import os
import subprocess
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from examples.flowgrpo_trainer.ltx2.prepare_data import _convert_split
from verl_omni.trainer.diffusion.v1 import PolicyGradientDiffusionTrainerV1Sync, resolve_diffusion_trainer_cls
from verl_omni.utils.misc.config import validate_composite_v1_config, validate_config
from verl_omni.workers.config.reward import (
    normalize_reward_config,
    parse_reward_model_config,
    validate_reward_model_terms,
)

_ROOT = Path(__file__).resolve().parents[3]
_LAUNCHER = _ROOT / "examples/dualgrpo_trainer/ltx2/run_ltx2_3_t2av_ar_lora_v1.sh"


@pytest.fixture
def launch(tmp_path, monkeypatch):
    commands = tmp_path / "bin"
    commands.mkdir()
    capture = tmp_path / "argv"
    python = commands / "python3"
    python.write_text('#!/usr/bin/env bash\nprintf "%s\\0" "$@" > "$CAPTURE"\n')
    python.chmod(0o755)
    monkeypatch.setenv("PATH", f"{commands}{os.pathsep}{os.environ['PATH']}")
    for key, value in {
        "CAPTURE": capture,
        "MODEL_PATH": tmp_path / "ltx model",
        "DATA_DIR": tmp_path / "train data",
        "OUTPUT_DIR": tmp_path / "outputs",
        "CLAP_MODEL_PATH": tmp_path / "clap",
        "IMAGEBIND_MODEL_PATH": tmp_path / "imagebind.pth",
        "NUM_GPUS": "4",
        "ROLLOUT_TP": "2",
        "TOTAL_TRAINING_STEPS": "2",
    }.items():
        monkeypatch.setenv(key, str(value))
    for key in ("AR_TEMPERATURE", "AR_TOP_K", "AR_TOP_P", "AR_REPETITION_PENALTY", "AR_RESPONSE_LENGTH"):
        monkeypatch.delenv(key, raising=False)
    return capture


@pytest.mark.parametrize(("top_k", "top_p"), [(0, 1.0), (1, 1.0), (0, 0.55)])
def test_ltx_ar_only_launcher_resolves_sync_v1_contract(launch, tmp_path, monkeypatch, top_k, top_p):
    if top_k != 0:
        monkeypatch.setenv("AR_TOP_K", str(top_k))
    if top_p != 1.0:
        monkeypatch.setenv("AR_TOP_P", str(top_p))
    subprocess.run(["bash", str(_LAUNCHER)], cwd=tmp_path, check=True, capture_output=True, timeout=15)
    args = launch.read_bytes().rstrip(b"\x00").decode().split("\x00")
    assert args[:2] == ["-m", "verl_omni.trainer.main_diffusion_v1"]
    with initialize_config_dir(config_dir=str(_ROOT / "verl_omni/trainer/config"), version_base=None):
        config = compose(config_name="diffusion_trainer", overrides=args[2:])
    OmegaConf.resolve(config)
    config = normalize_reward_config(config)
    validate_config(config)
    validate_composite_v1_config(config)
    validate_reward_model_terms(config)
    assert resolve_diffusion_trainer_cls(config) is PolicyGradientDiffusionTrainerV1Sync
    trainer = config.trainer
    actor = config.actor_rollout_ref
    assert trainer.use_v1 and trainer.v1.trainer_mode == "sync"
    assert trainer.total_training_steps == 2
    assert actor.model.path == str(tmp_path / "ltx model")
    assert config.data.train_files == str(tmp_path / "train data/train.parquet")
    assert actor.model.algorithm == "dual_grpo" and actor.model.train_ar and actor.model.freeze_diffusion
    assert actor.model.lora.merge is True
    assert list(actor.model.ar.target_modules) == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert actor.rollout.load_format == "safetensors"
    assert actor.rollout.agent.default_agent_loop == "composite_single_turn_agent"
    assert actor.rollout.agent.num_workers == 2
    assert actor.rollout.ar_calculate_log_probs and not actor.rollout.calculate_log_probs
    assert (actor.rollout.ar.top_k, actor.rollout.ar.top_p) == (top_k, top_p)
    assert not config.algorithm.rollout_correction.bypass_mode
    assert actor.rollout.ar.temperature == 1.0
    assert (actor.rollout.m, actor.rollout.n) == (4, 2)
    assert actor.model.attn_backend == "native" and actor.rollout.rollout_attn_backend == "TORCH_SDPA"
    assert actor.rollout.pipeline.output_type == "pt"
    assert (actor.rollout.val_kwargs.m, actor.rollout.val_kwargs.n) == (1, 1)
    assert actor.rollout.val_kwargs.ar.temperature == 0.0
    assert actor.rollout.val_kwargs.pipeline.output_type == "pt"
    assert config.reward.aggregation == "weighted_sum"
    assert set(config.reward.reward_functions) == {"clap", "imagebind"}
    for name, bundle_index, checkpoint in (("clap", 0, "clap"), ("imagebind", 1, "imagebind.pth")):
        scorer = config.reward.reward_functions[name]
        model = parse_reward_model_config(name, config.reward.models[name])
        assert scorer.required and scorer.model == name and scorer.weight == 1.0
        assert model.backend == "native" and model.placement.bundle_indices == [bundle_index]
        assert model.model_path == str(tmp_path / checkpoint)
    assert config.reward.reward_functions.imagebind.mode == "audio_video"


@pytest.mark.parametrize(
    "overrides", [("algorithm.rollout_correction.bypass_mode=true",), ("--cfg", "job", "trainer.use_v1=false")]
)
def test_ltx_ar_only_launcher_rejects_unscoped_overrides(launch, tmp_path, overrides):
    result = subprocess.run(["bash", str(_LAUNCHER), *overrides], cwd=tmp_path, capture_output=True, timeout=15)
    assert result.returncode == 2
    assert not launch.exists()


def test_ltx_ar_only_launcher_forwards_config_dump_flags(launch, tmp_path):
    subprocess.run(
        ["bash", str(_LAUNCHER), "--cfg", "job", "--resolve"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        timeout=15,
    )
    assert launch.read_bytes().rstrip(b"\x00").split(b"\x00")[-3:] == [b"--cfg", b"job", b"--resolve"]


def test_ltx_ar_only_launcher_rejects_invalid_training_inputs(launch, tmp_path, monkeypatch):
    for num_gpus, rollout_tp in ((3, 1), (4, 3)):
        monkeypatch.setenv("NUM_GPUS", str(num_gpus))
        monkeypatch.setenv("ROLLOUT_TP", str(rollout_tp))
        result = subprocess.run(["bash", str(_LAUNCHER)], cwd=tmp_path, capture_output=True, timeout=15)
        assert result.returncode == 2
        assert b"AR mini-batch" in result.stderr
        assert not launch.exists()

    monkeypatch.setenv("ROLLOUT_TP", "2")
    monkeypatch.setenv("AR_TEMPERATURE", "0.0")
    result = subprocess.run(["bash", str(_LAUNCHER)], cwd=tmp_path, capture_output=True, timeout=15)
    assert result.returncode == 2
    assert b"positive decimal" in result.stderr
    assert not launch.exists()


@pytest.mark.parametrize("rewrite_prompts", [False, True])
def test_ltx_rewrite_dataset_keeps_original_reward_reference(tmp_path, rewrite_prompts):
    prompt = "A fox walks across snow while a stream burbles."
    (tmp_path / "train.txt").write_text(f"{prompt}\n")
    row = _convert_split(tmp_path, "train", -1, rewrite_prompts=rewrite_prompts).iloc[0]

    assert row["reward_model"]["ground_truth"] == prompt
    assert row["prompt"][0]["role"] == "user"
    content = row["prompt"][0]["content"]
    if rewrite_prompts:
        assert "Revised Prompt:" in content and content.endswith(prompt)
    else:
        assert content == prompt
