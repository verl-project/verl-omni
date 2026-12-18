# DiffusionART Trainer

Last updated: 12/31/2026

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
> GPU run of its 150 steps (10.33 → 14.79 on 96 unseen prompts, validation
> reward 9.26 → 13.97 on 16 prompts; one run, the gain is mostly on the video
> rewards); the MiniMax-H3 recipe by CPU tests, a GPU smoke entry on the
> tiny-random checkpoint and two short GPU runs with the real checkpoint (at
> most two steps). See
> [Validation status](#validation-status).

An [LTX-2.3](#ltx-23-text-to-audio-video) and a
[MiniMax-H3](#minimax-h3-text-to-audio-video) text-to-audio-video recipe follow
the Qwen-Image one.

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

## MiniMax-H3 text-to-audio-video

[`minimax_h3/run_minimax_h3_t2va_lora.sh`](https://github.com/verl-project/verl-omni/blob/main/examples/diffusionart_trainer/minimax_h3/run_minimax_h3_t2va_lora.sh)
is the
[MiniMax-H3 DiffusionNFT T2VA recipe](https://github.com/verl-project/verl-omni/blob/main/examples/diffusionnft_trainer/minimax_h3/README.md)
with the algorithm and the rewards changed: same prompts, LoRA r64 / alpha 128
on the same targets, lr `3e-4`, 32 prompts x 16 samples, 256x384x121 frames,
10 rollout steps, validation at 512x768 with 40 steps. The rewards are the five
of the LTX-2.3 recipe above (VideoAlign and HPSv3 to video, AudioBox and CLAP
to audio, DeSync to both) instead of CLAP and ImageBind;
[Why not CLAP and ImageBind](#why-not-clap-and-imagebind) gives the reason. It
is configured for a single node with `8` GPUs and runs on the V1 trainer.

Prepare the data and the MiniMax-H3 checkpoint as the
[DiffusionNFT README](https://github.com/verl-project/verl-omni/blob/main/examples/diffusionnft_trainer/minimax_h3/README.md)
describes and the five reward checkpoints as the
[OmniNFT README](https://github.com/verl-project/verl-omni/blob/main/examples/omninft_trainer/ltx2/README.md)
describes, then launch:

```bash
MODEL_PATH=/path/to/MiniMax-H3 REWARD_ROOT=/path/to/omninft-rewards \
  bash examples/diffusionart_trainer/minimax_h3/run_minimax_h3_t2va_lora.sh
```

A checkpoint whose VAE ships its own modeling code (an `auto_map` entry in the
`FL2VA/video_vae` config) is refused by the rollout engine unless the
launch adds `+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.trust_remote_code=True`.

The launcher takes the same environment overrides as the DiffusionNFT one
(`DATA_DIR`, `OUTPUT_DIR`, `NUM_GPUS`, `ROLLOUT_TP`, `ROLLOUT_N`, `ACTOR_SP`, ...)
and the reward ones of the LTX-2.3 launcher (`REWARD_ROOT`,
`DESYNC_SOURCE_ROOT`, `VIDEOALIGN_DEVICES`, `HPSV3_DEVICES`, `AUDIOBOX_DEVICES`,
`CLAP_DEVICES`, `DESYNC_DEVICES`).

What differs from the DiffusionNFT launcher, and why:

| Setting | DiffusionNFT | DiffusionART | Reason |
|---|---|---|---|
| `algorithm.old_policy_decay_schedule`, `old_policy_update_interval` | `delayed_linear_to_0_999`, `2` | `copy`, `1` | The rollout policy is hard-copied every step; there is no EMA. |
| `algorithm.adv_mode`, `diffusion_loss.clip_ratio`, `mix_beta`, `ref_kl_coef`, `adv_clip_max` | set | not set | DiffusionNFT's loss settings; DiffusionART has no reward probability and no KL term. |
| `rollout.algo.noise_level`, `rollout.val_kwargs.algo.noise_level` | unset | `0.0` | The trainer requires an explicit ODE rollout. The H3 sampler is the same Euler ODE in both recipes. |
| `rollout.val_kwargs.algo.sde_window_size` | unset | `0` | Training requests record every visited state; validation requests record none. |
| `reward.models.*`, `reward.reward_functions.*` | CLAP (`laion/larger_clap_general`) and ImageBind, no routing | VideoAlign, HPSv3, AudioBox, CLAP (HTSAT-unfused) and DeSync with the keys, weights and `routing_weights` of the LTX-2.3 recipe, without its `prompt_key` | Guidance is computed per modality from the routed `reward/<name>` scores, and the video needs a reward that scores the picture (below). MiniMax-H3 prompts carry no per-modality reward text, so every scorer reads the full prompt. |
| Trainer | `main_diffusion` (`trainer.use_v1=false`) | `main_diffusion_v1` (sync, `drop_incomplete_groups`) | DiffusionART runs on the V1 trainer only. |

`ppo_mini_batch_size=16` of 32 prompts already gives the two updates per rollout
batch, and `algorithm.art_restore_zero_signal` keeps its default `false`.

MiniMax-H3 denoises video and audio on different sigma grids; the rollout
publishes both schedules and the loss uses each modality's own flow time (see
*Per-modality flow times* on the [algorithm page](../../docs/algo/diffusionart.md)).
Metrics appear as `actor/video/*` and `actor/audio/*`.

Memory: a training rollout keeps its 11 states of about 1.2 MiB each
(256x384x121 frames), 12.9 MiB per sample and about 6.6 GiB for the 512 samples
of one step, where DiffusionNFT keeps one state per sample. These sizes are
computed from the latent shape, not measured in a run. The five reward models
share the 8 GPUs with the rollout and the trainer (`offload=true`, devices as
in the LTX-2.3 launcher). Measured on 8×H200 with the shipped batch sizes:
about 62 GB per GPU during the actor update and a 76 GB peak during the
rollout.

The learning rate `3e-4` is the DiffusionNFT recipe's and has not been tuned
for DiffusionART. In the short runs listed under
[Validation status](#validation-status) the trust-region mask already held
back 11-15 % of the video items and 33-36 % of the audio items in the first
steps (1-6 % for LTX-2.3 at lr `3e-5`); lower it if `actor/*/mask_frac` stays
high.

### Why not CLAP and ImageBind

CLAP scores the audio and ImageBind the audio-video agreement; neither scores
the picture. In October 2026 an earlier implementation of DiffusionART (one
scalar reward for both modalities, the legacy trainer) was run with these two
rewards next to DiffusionNFT, on the same prompts and seeds. At step 10, on 128
fixed-seed validation prompts, the combined score had risen from .302 to .532
with DiffusionART and from .300 to .381 with DiffusionNFT, while the
DiffusionART clips had become near-black and static: against step 0, on 16
clips, luma x0.20, contrast x0.40 and motion x0.38 (DiffusionNFT: luma x1.02,
motion x0.76). With the five rewards the same implementation ran 60 steps
without black-out; its validation score rose from 9.63 to 14.25 and motion fell
to x0.49 of step 0.

These numbers are the reason for the reward choice. They come from an earlier
implementation and do not validate this recipe.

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
  peak during the rollout). One run of the 150 steps (2026-12-22 to
  2026-12-29) raises the combined reward on 96 prompts drawn from
  training-file rows the recipe does not read from 10.33 for the base model
  to 13.55 at step 30 and 14.79 at step 150 (mean per-prompt change +4.46,
  95% bootstrap interval +3.84 to +5.07; 88 of 96 prompts improve), and the
  recipe's own validation on 16 prompts from 9.26 to 13.97. Limits: one run,
  one sample per prompt, 150 steps (about a quarter of one pass); most of the
  gain is on the video rewards (HPSv3 7.21 → 10.91, VideoAlign 1.29 → 1.75 on
  the 96 prompts), DeSync (0.76 → 0.97) and AudioBox (0.355 → 0.415) rise
  mostly after step 30, and CLAP stays close to the base model. The figures
  are on the [algorithm page](../../docs/algo/diffusionart.md). There is
  no GPU smoke entry because the
  repository has no tiny-random LTX-2.3 checkpoint builder. LTX-2.3 comparison
  runs made in October 2026 used an earlier implementation and predate the
  per-prompt update split, the zero-signal restoration, the neutral STG default
  and the move to the NFT engine, so they do not validate this recipe.
- MiniMax-H3: CPU tests
  (`tests/pipelines/test_minimax_h3_diffusion_art_adapter_on_cpu.py`, which
  covers the recorded sampling pass with the sampler's arguments bound to the
  installed vLLM-Omni signatures and compared with those of the official pass,
  the training forward and the NFT engine path
  on a toy transformer; `tests/pipelines/test_minimax_h3_diffusion_art_recipe_on_cpu.py`,
  which composes and validates the launcher's exact arguments; and the
  per-modality flow-time cases of
  `tests/trainer/diffusion/test_diffusionart_on_cpu.py`). The GPU smoke entry
  `tests/special_e2e/run_diffusionart_minimax_h3.sh` runs this launcher on the
  tiny-random checkpoint (validation, then two steps), with one checkpoint-free
  reward per modality in place of the five rewards; it passed on 4 and on 8
  H200 GPUs on 2026-12-18. The two stub rewards return the same number, so it
  would not notice a swapped route. With the real checkpoint the recipe ran on
  one 8×H200 node on 2026-12-18: two training steps at 8 prompts × 8 samples,
  and validation before training plus one training step as shipped (512 clips:
  2717 s for the step, about 62 GB per GPU during the actor update, 76 GB peak
  during the rollout). That shows the path works, not that rewards improve.
  These GPU runs predate the vLLM-Omni and verl pin upgrades of late December
  2026 and were not repeated on the new pins.
  The DiffusionNFT launcher this recipe derives from runs on the
  legacy trainer (`trainer.use_v1=false`), so the rollout adapter it builds on
  is first used with the V1 trainer here. MiniMax-H3 runs made in
  October 2026 used an earlier implementation (one scalar reward for both
  modalities, the legacy trainer) and do not validate this recipe.
- No convergence claim is made for any recipe.
