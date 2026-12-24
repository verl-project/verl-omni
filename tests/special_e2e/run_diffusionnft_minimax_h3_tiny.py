#!/usr/bin/env python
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
"""MiniMax-H3 FL2VA DiffusionNFT GPU smoke runner.

Runs the tiny random-weight MiniMax-H3 checkpoint, synthetic FL2VA parquet data
and the deterministic test-local reward from the FlowGRPO smoke runner through
DiffusionNFT instead: ``default`` and ``old`` LoRA adapters, rollout from the
``old`` adapter, no rollout log-probabilities, and the NFT loss and old-policy
schedule of ``examples/diffusionnft_trainer/minimax_h3/run_minimax_h3_fl2va_lora.sh``.

``--trainer v1`` (default) launches the V1 sync trainer; ``--trainer v0`` runs
the same overrides on the legacy trainer for comparison.

Usage:
    python tests/special_e2e/run_diffusionnft_minimax_h3_tiny.py \
        --trainer v1 --num-gpus 2 --total-steps 2

Env overrides:
    MODEL_PATH  Tiny H3 checkpoint (default ``~/models/tiny-random/minimax-h3``)
    DATA_DIR    Dummy FL2VA parquet root (default ``~/data/dummy_h3_diffusionnft``)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))

from tests.special_e2e.build_minimax_h3_tiny_random import (  # noqa: E402
    DEFAULT_OUTPUT_DIR as _DEFAULT_TINY_MODEL_DIR,
)
from tests.special_e2e.build_minimax_h3_tiny_random import ensure_tiny_minimax_h3_checkpoint  # noqa: E402
from tests.special_e2e.create_dummy_h3_data import build_dummy_h3_fl2va_data  # noqa: E402
from tests.special_e2e.run_flowgrpo_minimax_h3_tiny import (  # noqa: E402
    _fixup_ld_library_path,
    _require_minimax_h3_diffusers,
    _tiny_patch_environment,
    _validate_actor_sp,
)

_DEFAULT_DATA_DIR = os.path.expanduser("~/data/dummy_h3_diffusionnft")
_TASK = "fl2va"
_N_RESP_PER_PROMPT = 2


def _hydra_overrides(
    *,
    trainer: str,
    tiny_model_dir: str,
    train_parquet: str,
    val_parquet: str,
    reward_stub_path: str,
    output_dir: str,
    num_gpus: int,
    actor_sp: int,
    rollout_tp: int,
    text_encoder_tp: int,
    total_training_steps: int,
    ray_num_cpus: int,
    height: int,
    width: int,
    num_frames: int,
    num_inference_steps: int,
) -> list[str]:
    """Build a minimal MiniMax H3 FL2VA DiffusionNFT Hydra invocation."""
    _validate_actor_sp(num_gpus, actor_sp)
    micro_bsz_per_gpu = 1
    mini_bsz = max(1, num_gpus * micro_bsz_per_gpu)
    train_batch_size = mini_bsz * _N_RESP_PER_PROMPT
    rollout_model = f"{tiny_model_dir}/FL2VA"
    actor_transformer = f"{tiny_model_dir}/transformer"
    h3_lora_targets = "['to_q','to_k','to_v','to_out.0','ff.net.0.proj','ff.net.2']"

    overrides = [
        # data
        f"data.train_files={train_parquet}",
        f"data.val_files={val_parquet}",
        f"data.train_batch_size={train_batch_size}",
        "data.val_max_samples=2",
        "data.max_prompt_length=256",
        "data.truncation=error",
        "data.seed=42",
        # DiffusionNFT direct-preference dispatch and old-policy schedule.
        "algorithm.trainer_type=direct_preference",
        "algorithm.sample_source=online",
        "algorithm.adv_mode=continuous",
        "algorithm.timestep_fraction=1.0",
        "algorithm.old_policy_decay_schedule=delayed_linear_to_0_999",
        "algorithm.old_policy_update_interval=2",
        # model
        f"actor_rollout_ref.model.path={rollout_model}",
        f"actor_rollout_ref.model.config_path={actor_transformer}",
        "+actor_rollout_ref.model.architecture=MiniMaxH3Pipeline",
        "actor_rollout_ref.model.external_lib=verl_omni.pipelines.minimax_h3_diffusion_nft",
        "actor_rollout_ref.model.algorithm=diffusion_nft",
        "actor_rollout_ref.model.model_type=diffusion_nft_model",
        "actor_rollout_ref.model.transformer_subfolder=transformer",
        "actor_rollout_ref.model.attn_backend=native",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        "actor_rollout_ref.model.lora_rank=8",
        "actor_rollout_ref.model.lora_alpha=16",
        "actor_rollout_ref.model.policy_state_adapters=['default','old']",
        f"actor_rollout_ref.model.target_modules={h3_lora_targets}",
        "actor_rollout_ref.model.fsdp_layer_prefixes=['transformer_blocks.','token_refiner.refiner_blocks.']",
        (
            "+actor_rollout_ref.actor.fsdp_config.wrap_policy."
            "transformer_layer_cls_to_wrap=[MiniMaxH3TransformerBlock,MiniMaxH3TokenRefinerBlock]"
        ),
        # actor
        "actor_rollout_ref.actor.strategy=fsdp2",
        "actor_rollout_ref.actor.optim.lr=1e-4",
        "actor_rollout_ref.actor.optim.weight_decay=1e-4",
        "actor_rollout_ref.actor.optim.betas=[0.9,0.999]",
        "actor_rollout_ref.actor.optim.override_optimizer_config={eps: 1e-8}",
        "actor_rollout_ref.actor.optim.clip_grad=1.0",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={mini_bsz}",
        f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={micro_bsz_per_gpu}",
        "actor_rollout_ref.actor.diffusion_loss.loss_mode=diffusion_nft",
        "actor_rollout_ref.actor.diffusion_loss.clip_ratio=1e-5",
        "actor_rollout_ref.actor.diffusion_loss.mix_beta=0.1",
        "actor_rollout_ref.actor.diffusion_loss.ref_kl_coef=0.0001",
        "actor_rollout_ref.actor.diffusion_loss.adv_clip_max=5.0",
        "actor_rollout_ref.actor.use_kl_loss=False",
        "actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16",
        "actor_rollout_ref.actor.fsdp_config.param_offload=True",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True",
        f"actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size={actor_sp}",
        # rollout
        "actor_rollout_ref.rollout.name=vllm_omni",
        # Only rollout loads the local tiny VAE's checkpoint-shipped modeling code.
        "+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.trust_remote_code=True",
        "actor_rollout_ref.rollout.max_num_seqs=1",
        "actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA",
        "actor_rollout_ref.rollout.rollout_adapter=old",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={rollout_tp}",
        f"actor_rollout_ref.rollout.n={_N_RESP_PER_PROMPT}",
        "actor_rollout_ref.rollout.seed=42",
        f"actor_rollout_ref.rollout.agent.num_workers={max(1, num_gpus // rollout_tp)}",
        "actor_rollout_ref.rollout.load_format=safetensors",
        "actor_rollout_ref.rollout.layered_summon=True",
        "actor_rollout_ref.rollout.calculate_log_probs=False",
        f"actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu={micro_bsz_per_gpu}",
        f"actor_rollout_ref.rollout.pipeline.task={_TASK}",
        "actor_rollout_ref.rollout.pipeline.frame_indices=[0]",
        f"actor_rollout_ref.rollout.pipeline.height={height}",
        f"actor_rollout_ref.rollout.pipeline.width={width}",
        f"actor_rollout_ref.rollout.pipeline.num_frames={num_frames}",
        "actor_rollout_ref.rollout.pipeline.aspect_ratio=16:9",
        "actor_rollout_ref.rollout.pipeline.frame_rate=24.0",
        f"actor_rollout_ref.rollout.pipeline.num_inference_steps={num_inference_steps}",
        "actor_rollout_ref.rollout.pipeline.true_cfg_scale=1.0",
        "actor_rollout_ref.rollout.pipeline.max_sequence_length=256",
        "actor_rollout_ref.rollout.pipeline.video_flow_shift=12.0",
        "+actor_rollout_ref.rollout.pipeline.output_type=np",
        # val kwargs are retained for config completeness; validation is disabled.
        f"actor_rollout_ref.rollout.val_kwargs.pipeline.task={_TASK}",
        "actor_rollout_ref.rollout.val_kwargs.pipeline.frame_indices=[0]",
        f"actor_rollout_ref.rollout.val_kwargs.pipeline.height={height}",
        f"actor_rollout_ref.rollout.val_kwargs.pipeline.width={width}",
        f"actor_rollout_ref.rollout.val_kwargs.pipeline.num_frames={num_frames}",
        "actor_rollout_ref.rollout.val_kwargs.pipeline.aspect_ratio=16:9",
        "actor_rollout_ref.rollout.val_kwargs.pipeline.frame_rate=24.0",
        f"actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps={num_inference_steps}",
        "actor_rollout_ref.rollout.val_kwargs.pipeline.true_cfg_scale=1.0",
        "+actor_rollout_ref.rollout.val_kwargs.pipeline.output_type=pt",
        f"actor_rollout_ref.rollout.text_encoder_tp_size={text_encoder_tp}",
        f"actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu={micro_bsz_per_gpu}",
        # reward: local stub only; no CLAP, ImageBind, or reward-model weights.
        "reward.num_workers=1",
        "reward.reward_model.enable=False",
        f"reward.custom_reward_function.path={reward_stub_path}",
        "reward.custom_reward_function.name=compute_score",
        "reward.aggregation=weighted_sum",
        # trainer
        "trainer.logger=console",
        "trainer.project_name=verl-test",
        f"trainer.experiment_name=diffusionnft-minimax-h3-tiny-{trainer}-{_TASK}",
        f"trainer.default_local_dir={output_dir}/checkpoints",
        f"trainer.validation_data_dir={output_dir}/validation_data",
        f"trainer.rollout_data_dir={output_dir}/rollout_data",
        "trainer.log_val_generations=0",
        "trainer.video_fps=24",
        "trainer.val_before_train=False",
        f"trainer.n_gpus_per_node={num_gpus}",
        "trainer.nnodes=1",
        "trainer.save_freq=-1",
        "trainer.test_freq=-1",
        "trainer.resume_mode=disable",
        "trainer.total_epochs=1",
        f"trainer.total_training_steps={total_training_steps}",
        f"ray_kwargs.ray_init.num_cpus={ray_num_cpus}",
    ]
    if trainer == "v1":
        overrides.extend(["trainer.use_v1=true", "trainer.v1.trainer_mode=sync"])
    else:
        overrides.append("trainer.use_v1=false")
    return overrides


def run_smoke(args: argparse.Namespace) -> int:
    """Run the MiniMax H3 FL2VA DiffusionNFT smoke on the selected trainer."""
    tiny_model_dir = os.path.expanduser(args.tiny_model_dir)
    data_dir = os.path.expanduser(args.data_dir)
    output_dir = os.path.join(os.path.expanduser(args.output_dir), args.trainer)
    os.makedirs(output_dir, exist_ok=True)

    print(f"[1/3] ensuring tiny MiniMax-H3 checkpoint at {tiny_model_dir}", flush=True)
    ensure_tiny_minimax_h3_checkpoint(tiny_model_dir, skip_if_exists=not args.force_rebuild)

    _validate_actor_sp(args.num_gpus, args.actor_sp)
    # One full batch per training step, so every step draws fresh prompts.
    train_batch_size = max(1, args.num_gpus) * _N_RESP_PER_PROMPT
    print(f"[2/3] ensuring dummy {_TASK} parquet at {data_dir}", flush=True)
    train_parquet, val_parquet = build_dummy_h3_fl2va_data(
        data_dir,
        train_size=train_batch_size * args.total_steps,
        val_size=2,
        # vLLM-Omni requires each source condition-image side to be >=256.
        image_width=max(args.width, 256),
        image_height=max(args.height, 256),
    )

    reward_stub_path = str(_REPO_ROOT / "tests" / "special_e2e" / "minimax_h3_dummy_reward.py")
    assert os.path.isfile(reward_stub_path), reward_stub_path

    _fixup_ld_library_path()
    os.environ.setdefault("FLASHINFER_DISABLE_VERSION_CHECK", "1")
    os.environ.setdefault("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", "0")

    overrides = _hydra_overrides(
        trainer=args.trainer,
        tiny_model_dir=tiny_model_dir,
        train_parquet=train_parquet,
        val_parquet=val_parquet,
        reward_stub_path=reward_stub_path,
        output_dir=output_dir,
        num_gpus=args.num_gpus,
        actor_sp=args.actor_sp,
        rollout_tp=args.rollout_tp,
        text_encoder_tp=args.text_encoder_tp,
        total_training_steps=args.total_steps,
        ray_num_cpus=args.ray_num_cpus,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        num_inference_steps=args.num_inference_steps,
    )
    entrypoint = "main_diffusion_v1" if args.trainer == "v1" else "main_diffusion"
    cmd = [sys.executable, "-m", f"verl_omni.trainer.{entrypoint}", *overrides, *args.extra_overrides]
    child_env = _tiny_patch_environment(tiny_model_dir, _TASK)
    print(
        f"[3/3] launching DiffusionNFT FL2VA {entrypoint} (num_gpus={args.num_gpus}, actor_sp={args.actor_sp}, "
        f"tp={args.rollout_tp}, te_tp={args.text_encoder_tp}, steps={args.total_steps})",
        flush=True,
    )
    print("  cmd:", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=str(_REPO_ROOT), env=child_env)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tiny MiniMax-H3 FL2VA DiffusionNFT GPU smoke coverage.")
    parser.add_argument("--trainer", choices=("v1", "v0"), default=os.environ.get("TRAINER", "v1"))
    parser.add_argument("--tiny-model-dir", default=os.environ.get("MODEL_PATH", _DEFAULT_TINY_MODEL_DIR))
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR", _DEFAULT_DATA_DIR))
    parser.add_argument(
        "--output-dir",
        default=str(_REPO_ROOT / "outputs" / "run_diffusionnft_minimax_h3_tiny"),
    )
    parser.add_argument("--num-gpus", type=int, default=int(os.environ.get("NUM_GPUS", 2)))
    parser.add_argument("--actor-sp", type=int, default=int(os.environ.get("ACTOR_SP", 1)))
    parser.add_argument("--rollout-tp", type=int, default=int(os.environ.get("ROLLOUT_TP", 1)))
    parser.add_argument("--text-encoder-tp", type=int, default=1)
    # Two steps reach the first old-adapter update (old_policy_update_interval=2).
    parser.add_argument("--total-steps", type=int, default=int(os.environ.get("TOTAL_TRAINING_STEPS", 2)))
    parser.add_argument("--ray-num-cpus", type=int, default=int(os.environ.get("RAY_NUM_CPUS", 40)))
    # H3 requires 4-15 output seconds; 97 frames at 24 fps is 4.04 seconds.
    parser.add_argument("--height", type=int, default=160)
    parser.add_argument("--width", type=int, default=288)
    parser.add_argument("--num-frames", type=int, default=97)
    parser.add_argument("--num-inference-steps", type=int, default=4)
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("extra_overrides", nargs="*", help="Extra Hydra overrides appended last.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    _require_minimax_h3_diffusers()
    rc = run_smoke(args)
    if rc != 0:
        sys.exit(rc)
    print(f"MiniMax-H3 tiny DiffusionNFT FL2VA smoke on the {args.trainer} trainer PASSED.")


if __name__ == "__main__":
    main()
