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

"""The MiniMax H3 DiffusionART launcher must pass the start-up validation and differ from DiffusionNFT's only
in the algorithm.

Nothing else exercises the launcher without a GPU node. This test runs it with a stand-in ``python3`` and
composes exactly the arguments it would hand to the trainer.
"""

import os
import subprocess
from pathlib import Path

from hydra import compose, initialize_config_dir
from verl.utils.misc.config import omega_conf_to_dataclass

import verl_omni
from verl_omni.agent_loop.diffusion_agent_loop import _config_to_sampling_dict
from verl_omni.trainer.diffusion.diffusion_algos import DiffusionARTLoss

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
LAUNCHER = "minimax_h3/run_minimax_h3_t2va_lora.sh"


def launcher_arguments(launcher: Path, tmp_path: Path) -> list[str]:
    """Run a launcher with a stand-in ``python3`` and return the arguments it passes to it."""
    work = tmp_path / launcher.parent.parent.name
    model = work / "model"
    for name in ("FL2VA", "transformer"):
        (model / name).mkdir(parents=True)
    python = work / "python3"
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$H3_TEST_ARGS"\n')
    python.chmod(0o755)
    args_path = work / "args.txt"
    subprocess.run(
        ["bash", str(launcher)],
        env={
            **os.environ,
            "PATH": f"{work}:{os.environ['PATH']}",
            "OUTPUT_DIR": str(work / "output"),
            "WORKSPACE": str(work),
            "MODEL_PATH": str(model),
            "H3_TEST_ARGS": str(args_path),
        },
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.replace(str(work), "/work") for line in args_path.read_text().splitlines()]


def test_recipe_launcher_composes_validates_and_changes_only_the_algorithm(tmp_path):
    arguments = launcher_arguments(EXAMPLES / "diffusionart_trainer" / LAUNCHER, tmp_path)
    assert arguments[:2] == ["-m", "verl_omni.trainer.main_diffusion_v1"]
    overrides = arguments[2:]
    with initialize_config_dir(config_dir=str(Path(verl_omni.__file__).parent / "trainer/config"), version_base=None):
        config = compose(config_name="diffusion_trainer", overrides=overrides)

    DiffusionARTLoss.validate_trainer_config(config)
    assert config.trainer.use_v1 and config.actor_rollout_ref.model.model_type == "diffusion_nft_model"
    assert config.data.train_batch_size == 2 * config.actor_rollout_ref.actor.ppo_mini_batch_size
    # Every reward function is routed, so both modalities receive guidance.
    DiffusionARTLoss._routing_matrix(config.reward.reward_functions)
    assert config.reward.aggregation == "weighted_sum"

    rollout = omega_conf_to_dataclass(config.actor_rollout_ref.rollout)
    training = {**_config_to_sampling_dict(rollout.pipeline), **_config_to_sampling_dict(rollout.algo)}
    assert training["noise_level"] == 0.0 and not rollout.calculate_log_probs
    # Training requests record every ODE state; validation requests (40 steps at 512 x 768) record none.
    assert training["sde_window_size"] is None
    validation = {
        **training,
        **_config_to_sampling_dict(rollout.val_kwargs.pipeline),
        **_config_to_sampling_dict(rollout.val_kwargs.algo),
    }
    assert (validation["noise_level"], validation["sde_window_size"]) == (0.0, 0)
    assert (validation["num_inference_steps"], validation["height"], validation["width"]) == (40, 512, 768)

    # Against the DiffusionNFT launcher: same model, data, LoRA, optimizer, sampler and rewards.
    nft = launcher_arguments(EXAMPLES / "diffusionnft_trainer" / LAUNCHER, tmp_path)
    assert nft[:2] == ["-m", "verl_omni.trainer.main_diffusion"]
    art_only, nft_only = sorted(set(overrides) - set(nft[2:])), sorted(set(nft[2:]) - set(overrides))
    assert art_only == [
        "+reward.reward_functions.clap.routing_weights={video:0.0,audio:1.0}",
        "+reward.reward_functions.imagebind.routing_weights={video:1.0,audio:1.0}",
        "actor_rollout_ref.actor.diffusion_loss.loss_mode=diffusion_art",
        "actor_rollout_ref.model.algorithm=diffusion_art",
        "actor_rollout_ref.rollout.algo.noise_level=0.0",
        "actor_rollout_ref.rollout.val_kwargs.algo.noise_level=0.0",
        "actor_rollout_ref.rollout.val_kwargs.algo.sde_window_size=0",
        "algorithm.old_policy_decay_schedule=copy",
        "algorithm.old_policy_update_interval=1",
        "trainer.project_name=diffusion_art",
        "trainer.use_v1=true",
        "trainer.v1.sampler.drop_incomplete_groups=True",
        "trainer.v1.trainer_mode=sync",
    ]
    assert nft_only == [
        "actor_rollout_ref.actor.diffusion_loss.adv_clip_max=5.0",
        "actor_rollout_ref.actor.diffusion_loss.clip_ratio=1e-5",
        "actor_rollout_ref.actor.diffusion_loss.loss_mode=diffusion_nft",
        "actor_rollout_ref.actor.diffusion_loss.mix_beta=0.1",
        "actor_rollout_ref.actor.diffusion_loss.ref_kl_coef=0.0001",
        "actor_rollout_ref.model.algorithm=diffusion_nft",
        "algorithm.adv_mode=continuous",
        "algorithm.old_policy_decay_schedule=delayed_linear_to_0_999",
        "algorithm.old_policy_update_interval=2",
        "trainer.project_name=diffusion_nft",
        "trainer.use_v1=false",
    ]
