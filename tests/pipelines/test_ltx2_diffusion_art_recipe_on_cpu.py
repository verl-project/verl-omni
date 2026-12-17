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

"""The LTX-2.3 DiffusionART launcher must pass the start-up validation and sample what training can reproduce.

The recipe is a launcher plus a YAML file, and nothing else exercises the two together without a GPU node.
This test runs the launcher with a stand-in ``python3`` and composes exactly the arguments it would hand to
the trainer.
"""

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
from verl.utils.config import omega_conf_to_dataclass

from verl_omni.agent_loop.diffusion_agent_loop import _config_to_sampling_dict
from verl_omni.pipelines.ltx2_diffusion_art.config import LTXARTPipelineConfig
from verl_omni.pipelines.ltx2_flow_grpo.common import LTX_NEUTRAL_GUIDANCE
from verl_omni.trainer.diffusion.diffusion_algos import DiffusionARTLoss
from verl_omni.workers.rollout.vllm_rollout.vllm_omni_diffusion_strategy import DiffusionStrategy


def test_recipe_launcher_composes_validates_and_keeps_training_rollouts_cfg_only(tmp_path):
    """Compose exactly what the launcher passes to the trainer and run the start-up validation on it."""
    recipe_dir = Path(__file__).resolve().parents[2] / "examples/diffusionart_trainer/ltx2"
    args_path = tmp_path / "args.txt"
    python = tmp_path / "python3"
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$LTX_TEST_ARGS"\n')
    python.chmod(0o755)
    subprocess.run(
        ["bash", str(recipe_dir / "run_ltx2_3_t2av_lora.sh")],
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "OUTPUT_DIR": str(tmp_path / "output"),
            "MODEL_PATH": str(tmp_path),
            "LTX_TEST_ARGS": str(args_path),
        },
        check=True,
        capture_output=True,
        text=True,
    )
    module, *arguments = args_path.read_text().splitlines()[1:]
    assert module == "verl_omni.trainer.main_diffusion_v1"
    assert arguments[:2] == [f"--config-dir={recipe_dir}", "--config-name=ltx2_diffusionart"]
    model_overrides = [
        "+actor_rollout_ref.model.architecture=LTX2Pipeline",
        "++actor_rollout_ref.model.load_tokenizer=False",
    ]
    overrides = arguments[2:] + model_overrides
    with initialize_config_dir(config_dir=str(recipe_dir), version_base=None):
        config = compose(config_name="ltx2_diffusionart", overrides=overrides)

    DiffusionARTLoss.validate_trainer_config(config)
    assert config.trainer.use_v1 and config.actor_rollout_ref.model.model_type == "diffusion_nft_model"
    assert config.data.train_batch_size == 2 * config.actor_rollout_ref.actor.ppo_mini_batch_size
    # The actor model config needs no LTX guidance field: the training forward reads the rollout's ``cfg_scales``.
    model_config = DiffusionStrategy(SimpleNamespace()).init_model_config(config.actor_rollout_ref.model)
    assert model_config.pipeline.guidance_scale is None

    rollout = omega_conf_to_dataclass(config.actor_rollout_ref.rollout)
    assert isinstance(rollout.pipeline, LTXARTPipelineConfig)
    assert isinstance(rollout.val_kwargs.pipeline, LTXARTPipelineConfig)
    training = {**_config_to_sampling_dict(rollout.pipeline), **_config_to_sampling_dict(rollout.algo)}
    assert training["noise_level"] == 0.0 and not rollout.calculate_log_probs
    assert (training["video_cfg_scale"], training["audio_cfg_scale"]) == (1.5, 3.0)
    assert {key: training[key] for key in LTX_NEUTRAL_GUIDANCE} == LTX_NEUTRAL_GUIDANCE
    # Validation keeps the official LTX-2.3 guidance, which the DiffusionART sampler applies only when asked.
    validation = {**training, **_config_to_sampling_dict(rollout.val_kwargs.pipeline)}
    assert (validation["video_cfg_scale"], validation["audio_cfg_scale"]) == (3.0, 7.0)
    assert (validation["video_stg_scale"], validation["video_modality_scale"]) == (1.0, 3.0)
    assert validation["audio_rescale_scale"] == 0.7 and validation["num_inference_steps"] == 40
    # Every reward function is routed, so both modalities receive guidance.
    DiffusionARTLoss._routing_matrix(config.reward.reward_functions)
    assert config.reward.aggregation == "weighted_sum"
