# FlowRDM Trainer

Last updated: 01/01/2027

This example post-trains `stabilityai/stable-diffusion-3.5-medium` with
[FlowRDM](../../docs/algo/flowrdm.md) (*Flow Model Post-Training as
Representation Distribution Matching*,
[arXiv:2612.16508](https://arxiv.org/abs/2612.16508),
[vita-epfl/FlowRDM](https://github.com/vita-epfl/FlowRDM)) on the OCR text
rendering task, using `vllm-omni` rollout and `Qwen/Qwen2.5-VL-3B-Instruct` as
the OCR reward model.

FlowRDM is an online direct-preference algorithm in verl-omni's taxonomy:
rollouts sample stochastic trajectories (`rollout.algo.noise_level=0.7`) with
the `old` LoRA adapter without computing sampler log-probabilities, each
prompt's clean endpoints are matched to their reward-weighted target
distribution via an MMD witness gradient in frozen base DiT CLIP text-stream
features plus clean latents (`dit_text_latent`), and the pulled-back per-sample
directions supervise visited states across two disjoint trust-region-masked
velocity regression updates per rollout batch before hard-copying `default`
into `old`.

## Installation

Follow the [installation guide](../../docs/start/install.md), then install the
OCR reward dependency:

```bash
uv pip install -e ".[ocr]"
```

By default, the script uses 2 actor/rollout GPUs and 1 dedicated reward GPU
(`NUM_GPUS_ACTOR_ROLLOUT=2`, `NUM_GPUS_REWARD=1`), fitting on a single 4-GPU or
8-GPU node. Its batch sizes (`TRAIN_BATCH_SIZE=8`, `PPO_MINI_BATCH_SIZE=4`,
`N_RESP_PER_PROMPT=16`, `PPO_MICRO_BATCH_SIZE_PER_GPU=4`) also divide cleanly
for `NUM_GPUS_ACTOR_ROLLOUT=4` or `8`.

## Prepare the dataset

Obtain the raw OCR prompts from the Flow-GRPO repository
(https://github.com/yifan123/flow_grpo/tree/main/dataset/ocr), place them under
`$WORKSPACE/data/ocr` (`WORKSPACE` defaults to `$HOME`), and preprocess them
into SD3 parquet files:

```bash
export WORKSPACE=${WORKSPACE:-$HOME}
export DATA_DIR=${DATA_DIR:-"$WORKSPACE/data/ocr/sd3"}
python3 examples/flowgrpo_trainer/data_process/sd3_ocr.py \
  --input_dir "$WORKSPACE/data/ocr" \
  --output_dir "$DATA_DIR"
```

This writes `$DATA_DIR/train.parquet` and `$DATA_DIR/test.parquet` to the directory used by the launcher.

## Launch

Run from the repository root:

```bash
bash examples/flowrdm_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh
```

[`sd35/run_sd35_medium_ocr_lora_v1.sh`](https://github.com/verl-project/verl-omni/blob/main/examples/flowrdm_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh)
shares the SD3.5-Medium OCR dataset, `Qwen/Qwen2.5-VL-3B-Instruct` judge, LoRA
targets (`rank=32`, `alpha=64`), 384x384 rollout resolution, and FSDP2 settings
with the [AWM SD3.5 recipe](https://github.com/verl-project/verl-omni/blob/main/examples/awm_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh),
running on `NFTDiffusersFSDPEngine` and the V1 synchronous trainer
(`verl_omni.trainer.main_diffusion_v1`). The following excerpt shows the
algorithm settings. See the [configuration example](../../docs/algo/flowrdm.md#configuration)
for the batch layout, LoRA rank and sequence parallelism settings.

```bash
actor_rollout_ref.model.algorithm=flow_rdm
actor_rollout_ref.model.model_type=diffusion_nft_model
actor_rollout_ref.actor.strategy=fsdp2
actor_rollout_ref.actor.diffusion_loss.loss_mode=flow_rdm
actor_rollout_ref.actor.diffusion_loss.flowrdm_kernel=gaussian
actor_rollout_ref.actor.diffusion_loss.flowrdm_bandwidth_multiplier=0.5
actor_rollout_ref.actor.diffusion_loss.flowrdm_step_size=1.0
actor_rollout_ref.actor.diffusion_loss.flowrdm_representation_mode=dit_text_latent
actor_rollout_ref.model.policy_state_adapters='["default","old"]'
actor_rollout_ref.rollout.rollout_adapter=old
actor_rollout_ref.rollout.calculate_log_probs=False
actor_rollout_ref.rollout.algo.noise_level=0.7
actor_rollout_ref.rollout.algo.sde_window_size=null
actor_rollout_ref.rollout.algo.sde_window_range=null
actor_rollout_ref.actor.ppo_epochs=1
actor_rollout_ref.actor.shuffle=False
algorithm.trainer_type=direct_preference
algorithm.sample_source=online
algorithm.old_policy_decay_schedule=copy
algorithm.old_policy_update_interval=1
trainer.use_v1=True
trainer.v1.trainer_mode=sync
trainer.v1.sampler.drop_incomplete_groups=True
```

Environment variables accepted by the launcher include `DATA_DIR`, `MODEL_PATH`,
`REWARD_MODEL_PATH`, `SAVE_DIR`, `NUM_GPUS_ACTOR_ROLLOUT`, `NUM_GPUS_REWARD`,
`TOTAL_TRAINING_STEPS`, and `FA3=1`, plus trailing Hydra CLI overrides. For
example, to run the linear-kernel latent-space ablation (recovering
DiffusionART's group direction in the same loop):

```bash
bash examples/flowrdm_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh \
  actor_rollout_ref.actor.diffusion_loss.flowrdm_kernel=linear \
  actor_rollout_ref.actor.diffusion_loss.flowrdm_representation_mode=latent
```

## Key knobs

| Flag | Default | Meaning |
|---|---|---|
| `actor_rollout_ref.actor.diffusion_loss.flowrdm_kernel` | `gaussian` | MMD kernel (`gaussian` for per-sample RBF matching; `linear` for group-mean dot-product matching). |
| `actor_rollout_ref.actor.diffusion_loss.flowrdm_bandwidth_multiplier` | `0.5` | Multiplier applied to median within-group Euclidean feature distances when freezing Gaussian bandwidths on the first active actor mini-batch across all data-parallel ranks. |
| `actor_rollout_ref.actor.diffusion_loss.flowrdm_step_size` | `1.0` | Step size $\eta$ scaling the unit-RMS pulled-back velocity direction $g_i$ in $v_{\text{old}}(s_t) - \eta \, g_i$. |
| `actor_rollout_ref.actor.diffusion_loss.flowrdm_representation_mode` | `dit_text_latent` | Representation $\phi(x_0)$: `dit_text_latent` (frozen base SD3 DiT CLIP text hidden states at blocks 6/8/12 + clean latent) or `latent` (identity on $x_0$). |
| `actor_rollout_ref.actor.diffusion_loss.flowrdm_feature_chunk` | `8` | Samples per no-grad forward chunk when extracting frozen base DiT features. |
| `actor_rollout_ref.actor.diffusion_loss.flowrdm_pull_back_chunk` | `4` | Samples per forward + vector-Jacobian product chunk when pulling feature directions back to latent space. |
| `actor_rollout_ref.actor.diffusion_loss.flowrdm_fixed_bandwidths` | `null` | Optional mapping of active representation entry keys (`"latent"`, `"text_b6_s65"`, `"text_b8_s50"`, `"text_b12_s80"` for SD3 `dit_text_latent`; `"latent"` for `latent`) to fixed positive Gaussian bandwidths; when set, all active representation keys must be supplied. |
| `actor_rollout_ref.actor.diffusion_loss.art_mask_threshold` | `1e-5` | Reference-SDE outward-drift threshold $\delta$ for the trust-region velocity mask. |
| `actor_rollout_ref.actor.diffusion_loss.art_reference_noise_level` | `0.8` | Reference-SDE noise level $\nu$ used in the drift proxy. |

## Validation status

- CPU unit tests: `tests/trainer/diffusion/test_flowrdm_on_cpu.py`,
  `tests/pipelines/test_sd3_flow_rdm_on_cpu.py`, and
  `tests/workers/test_diffusers_fsdp_engine_on_cpu.py` cover config validation,
  MMD witness gradients, bandwidth estimation and freezing, linear-kernel
  equivalence to group covariance directions, SD3 rollout/training adapters, and
  `NFTDiffusersFSDPEngine` custom `forward_backward_batch` dispatch.
