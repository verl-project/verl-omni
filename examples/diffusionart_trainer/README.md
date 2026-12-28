# DiffusionART Trainer

Last updated: 12/28/2026

This example post-trains `Qwen/Qwen-Image` with
[DiffusionART](../../docs/algo/diffusionart.md) (aggregation-first reward
tilting, [arXiv:2610.12572](https://arxiv.org/abs/2610.12572)) on the OCR text
rendering task, using `vllm-omni` rollout and `Qwen/Qwen3-VL-8B-Instruct` as the
OCR reward model.

DiffusionART is an online direct-preference algorithm in verl-omni's taxonomy:
rollouts are deterministic ODE trajectories sampled with the `old` LoRA adapter,
the actor trains from the states those trajectories visited, and the `default`
adapter is updated. There is no likelihood ratio, no differentiable reward, no EMA
schedule and no KL term.

> **Status:** CPU math tests + golden equivalence to the authors' code, and a GPU
> smoke entry for Qwen-Image. The LTX-2.3 recipe is covered by CPU tests and one
> GPU run of its first 30 steps (validation reward 9.26 → 12.90 on 16 prompts,
> 10.33 → 13.55 on 96 unseen prompts; one run, audio rewards mostly flat). See
> [Validation status](#validation-status).

An [LTX-2.3 text-to-audio-video recipe](#ltx-23-text-to-audio-video) follows the
Qwen-Image one.

## Installation

Follow the [installation guide](../../docs/start/install.md), then install the OCR
reward dependency:

```bash
uv pip install -e ".[ocr]"
```

The script is configured for a single node with `4` GPUs.

## Prepare the dataset

Obtain the raw OCR dataset from the original Flow-GRPO repository
(https://github.com/yifan123/flow_grpo/tree/main/dataset/ocr), place it under
`$WORKSPACE/data/ocr` (`WORKSPACE` defaults to `$HOME`) and preprocess it:

```bash
export WORKSPACE=${WORKSPACE:-$HOME}
python3 examples/flowgrpo_trainer/data_process/qwenimage_ocr.py \
  --input_dir "$WORKSPACE/data/ocr" \
  --output_dir "$WORKSPACE/data/ocr"
```

This produces `$WORKSPACE/data/ocr/train.parquet` and `$WORKSPACE/data/ocr/test.parquet`.

## Launch

The launcher reads the `WORKSPACE` set in the preparation step:

```bash
bash examples/diffusionart_trainer/qwen_image/run_qwen_image_ocr_lora.sh
```

[`qwen_image/run_qwen_image_ocr_lora.sh`](https://github.com/verl-project/verl-omni/blob/main/examples/diffusionart_trainer/qwen_image/run_qwen_image_ocr_lora.sh)
mirrors the DiffusionNFT Qwen-Image OCR recipe (data, reward, LoRA targets,
512x512, 10 rollout steps, 16 samples per prompt, lr `3e-4`) and changes only the
algorithm dispatch and the DiffusionART knobs. It runs on the NFT engine and the
V1 trainer (`verl_omni.trainer.main_diffusion_v1`); the legacy trainer is rejected
at start-up:

```bash
actor_rollout_ref.model.algorithm=diffusion_art
actor_rollout_ref.model.model_type=diffusion_nft_model
actor_rollout_ref.actor.diffusion_loss.loss_mode=diffusion_art
actor_rollout_ref.model.policy_state_adapters='["default","old"]'
actor_rollout_ref.rollout.rollout_adapter=old
actor_rollout_ref.rollout.algo.noise_level=0.0
algorithm.trainer_type=direct_preference
algorithm.sample_source=online
algorithm.old_policy_decay_schedule=copy
trainer.use_v1=true
trainer.v1.sampler.drop_incomplete_groups=True
```

The paper's two disjoint updates per rollout batch are expressed through
`ppo_mini_batch_size = data.train_batch_size / 2` (`12` of `24` prompts here); the
trainer logs a warning for any other split so the one-update ablation stays
possible.

## Key knobs

| Flag | Default | Meaning |
|---|---|---|
| `actor_rollout_ref.actor.diffusion_loss.art_guidance_gain` | `1.0` | Multiplier on the unit-RMS guidance `G(c)`. The paper uses `1`. |
| `actor_rollout_ref.actor.diffusion_loss.art_mask_threshold` | `1e-5` | Drift threshold `delta` above which outward updates are masked. |
| `actor_rollout_ref.actor.diffusion_loss.art_reference_noise_level` | `0.8` | `nu` of the reference SDE behind the drift score (paper Eq. 7). |
| `algorithm.art_pairwise_reward` | `false` | DiffusionART-Pairwise: random disjoint win/lose pairs replace the scalar rewards; ties become restore anchors. |
| `algorithm.art_exclude_final_step` | `true` | Drop the last ODE position from the trainable state pool (paper recipes). |
| `algorithm.timestep_fraction` | `1.0` | Fraction of visited ODE states trained per rollout. |
| `algorithm.art_split_groups_across_updates` | `true` | Each optimizer update gets `n / updates` trajectories of every prompt (reference since 2026-10-16); needs `actor.shuffle=false`. |
| `algorithm.art_restore_zero_signal` | `false` | Scalar mode: constant-reward groups train toward `v_old`. The LTX-2.3 recipe sets `true`. |
| `algorithm.art_timestep_selection` | `configured` | `high_noise` = DiffusionART-Flash: two of the first four ODE positions per rollout. |

## LTX-2.3 text-to-audio-video

[`ltx2/run_ltx2_3_t2av_lora.sh`](https://github.com/verl-project/verl-omni/blob/main/examples/diffusionart_trainer/ltx2/run_ltx2_3_t2av_lora.sh)
with
[`ltx2/ltx2_diffusionart.yaml`](https://github.com/verl-project/verl-omni/blob/main/examples/diffusionart_trainer/ltx2/ltx2_diffusionart.yaml)
is the [LTX-2.3 OmniNFT recipe](https://github.com/verl-project/verl-omni/blob/main/examples/omninft_trainer/ltx2/README.md) with the
algorithm changed: same VGGSound prompts, five rewards and routing weights
(VideoAlign and HPSv3 to video, AudioBox and CLAP to audio, DeSync to both),
LoRA r32 / alpha 64, lr `3e-5`, 32 prompts x 8 samples, 256x384x121 frames,
20 rollout steps, 150 training steps. It is configured for a single node with
`8` GPUs and runs on the V1 trainer.

Prepare the data, the LTX-2.3 checkpoint and the reward checkpoints exactly as
the [OmniNFT README](https://github.com/verl-project/verl-omni/blob/main/examples/omninft_trainer/ltx2/README.md) describes, then launch:

```bash
bash examples/diffusionart_trainer/ltx2/run_ltx2_3_t2av_lora.sh
```

`DATA_DIR`, `MODEL_PATH` (or `MODEL_ROOT`), `REWARD_ROOT`, `OUTPUT_DIR`,
`NUM_GPUS` and `ROLLOUT_TP` override the defaults.

What differs from the OmniNFT configuration, and why:

| Setting | OmniNFT | DiffusionART | Reason |
|---|---|---|---|
| `algorithm.old_policy_decay_schedule` | `linear_to_0_5` | `copy` | The rollout policy is hard-copied every step; there is no EMA. |
| `actor.ppo_mini_batch_size` | `32` | `16` | Two disjoint updates per rollout batch of 32 prompts. |
| `rollout.algo.noise_level` | unset | `0.0` | The rollout is an ODE whose visited states are trained. |
| Training-side CFG | `model.pipeline.guidance_scale=1.0` | the rollout's `cfg_scales` (video `1.5`, audio `3.0`) | `v_old` is recomputed by the training forward, so it must apply the rollout's guidance. |
| Training-rollout STG | unset (the LTX-2.3 sampler default, `1.0`) | `0.0` | The training forward reproduces CFG only. Validation asks for STG `1.0` explicitly, so both recipes validate with the same guidance. |
| `reward.aggregation` | `preserve_components` | `weighted_sum` | `preserve_components` is reserved for OmniNFT; DiffusionART routes the `reward/<name>` scores that `weighted_sum` attaches. |
| `algorithm.art_restore_zero_signal` | n/a | `true` | A prompt whose routed reward is constant for one modality restores that modality toward `v_old`. |
| Trainer | `main_diffusion` | `main_diffusion_v1` (sync, `drop_incomplete_groups`) | DiffusionART runs on the V1 trainer only. |

Guidance is computed per modality from the routed rewards and the loss is the
mean of the video and the audio loss; metrics appear as `actor/video/*` and
`actor/audio/*`; see the *Audio-video latents* section of the
[algorithm page](../../docs/algo/diffusionart.md).
Classifier-free guidance doubles the transformer passes of every training
forward relative to OmniNFT's guidance-free one; lower
`actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu` if a rank runs out of
memory (the per-rank mini batch of `16` samples must stay divisible by it).

## Validation status

- CPU unit tests: `tests/trainer/diffusion/test_diffusionart_math_on_cpu.py`,
  `tests/trainer/diffusion/test_diffusionart_on_cpu.py`,
  `tests/pipelines/test_qwen_image_diffusion_art_training_on_cpu.py` and the
  golden-value test `tests/trainer/diffusion/test_diffusionart_golden_on_cpu.py`
  (fixture generated from vanzll/DiffusionART @ `8652c8a`; math matches to fp32
  round-off; the reference's `src/visual_rl/algorithms/` code was unchanged
  through `b51e6ec`, 2026-10-30, the last reference commit compared).
- GPU: the GPU smoke entry (tiny Qwen-Image, on the NFT engine) passed in this
  repository's GPU smoke CI on 2026-12-16 on the current vLLM-Omni pin.
- LTX-2.3: CPU tests
  (`tests/pipelines/test_ltx2_diffusion_art_adapter_on_cpu.py`,
  `tests/pipelines/test_ltx2_diffusion_art_training_on_cpu.py`,
  `tests/pipelines/test_ltx2_diffusion_art_recipe_on_cpu.py`, which composes
  and validates the launcher's exact arguments, and the audio-video cases of
  `tests/trainer/diffusion/test_diffusionart_on_cpu.py`). The recipe also
  ran on one 8×H200 node on 2026-12-18: two training steps at 8 prompts × 8
  samples, and validation before training plus one training step as shipped
  (2048 s for the step, about 40 GB per GPU during the actor update, 62 GB
  peak during the rollout). The first 30 of the 150 steps (2026-12-22 to
  2026-12-24) raise the combined validation reward on the 16 validation
  prompts from 9.26 to 12.90 (11.27 at step 10, 12.18 at step 20). On 96
  prompts drawn from training-file rows the recipe does not read, the step-30
  checkpoint scores 13.55 against 10.33 for the base model (mean per-prompt
  change +3.22, 95% bootstrap interval +2.81 to +3.63; 93 of 96 prompts
  improve). Limits: one run, one sample per prompt, 16 validation prompts, 30
  steps; the gain is almost entirely on the video rewards (VideoAlign 1.68 →
  2.00, HPSv3 5.80 → 9.01) while the audio rewards stay close to the base
  model (AudioBox 0.28 → 0.33, CLAP 0.71 → 0.69, DeSync 0.80 → 0.86). The
  table is on the [algorithm page](../../docs/algo/diffusionart.md). There is
  no GPU smoke entry because the
  repository has no tiny-random LTX-2.3 checkpoint builder. LTX-2.3 comparison
  runs made in October 2026 used an earlier implementation and predate the
  per-prompt update split, the zero-signal restoration, the neutral STG default
  and the move to the NFT engine, so they do not validate this recipe.
- No convergence claim is made for either recipe.
