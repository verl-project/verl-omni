# LTX-2.3 audio-video DualGRPO and Rewriter-only Training

Last updated: 12/14/2026

These recipes post-train `dg845/LTX-2.3-Diffusers` with **DualGRPO** for
text-to-audio-video (T2AV) or post-train text encoder as the prompt rewriter only. 
The Gemma text encoder rewrites each prompt, then
the LTX transformer samples joint audio-video with CPS transitions under
vLLM-Omni. The v0 trainer (`trainer.use_v1=false`) runs the shared composite path
(`composite_single_turn_agent`). LTX prompt tokenization uses
`prepare_diffusion_prompt` on the DualGRPO rollout.

For the Qwen-Image DualGRPO overview, see
[DualGRPO Trainer](../../../docs/examples/dualgrpo_trainer.md). For the shared FlowGRPO denoising loss used
by the DiT update, see [Algorithms - Flow-GRPO](../../../docs/algo/flowgrpo.md).

## What the recipes train

Both launchers keep `actor_rollout_ref.model.train_ar=True` and share one
outcome reward: CLAP plus ImageBind, aggregated as `reward/combined`. There is
no separate `ar` reward term. The trainer averages that combined score over the
`n` samples of each reasoning trace and uses the mean as the Gemma outcome
reward. DiT training uses the per-sample combined score.

- **AR + DiT joint training** (`run_ltx2_3_t2av_lora.sh`): Gemma and the LTX
  transformer both receive DualGRPO updates. Defaults are `rollout.m=4` and
  `rollout.n=4`.
- **AR-only training** (`run_ltx2_3_*_ar*_grpo.sh`): as known as prompt rewriter training,
  sets `actor_rollout_ref.model.freeze_diffusion=True`, so only Gemma is updated.
  Rollout still samples audio-video for scoring. The wrapper raises
  `rollout.m=8` and sets `rollout.n=1` so each rewrite is scored once.

DiT LoRA targets match the LTX FlowGRPO list. Gemma LoRA uses
`actor_rollout_ref.model.ar.target_modules=all-linear`, with
`lora.merge=True` so vLLM-Omni can load the rewritten text-encoder weights.

## Prepare data

Use the same VidProM prompt split and parquet conversion as the LTX FlowGRPO
recipe. Follow
[Prepare data](../../../docs/examples/ltx2/flowgrpo_trainer_ltx2.md#prepare-data)
in FlowGRPO recipe, then point `DATA_DIR` at
`$WORKSPACE/data/vid_prompt/verl_omni` for T2AV task,
or `$WORKSPACE/data/ltx2_ti2va/verl_omni` for TI2VA task.

## Install reward dependencies

Reward wiring matches LTX FlowGRPO: CLAP on `cuda:0` in the shared reward
worker, plus a native ImageBind worker on bundle 1. Follow
[Install reward dependencies](../../../docs/examples/ltx2/flowgrpo_trainer_ltx2.md#install-reward-dependencies)
before launching.

## Launch

Here are the training examples:

### AR + DiT joint T2AV

```bash
bash examples/dualgrpo_trainer/ltx2/run_ltx2_3_t2av_lora.sh # LoRA
```

### AR-only T2AV or TI2VA

```bash
# T2AV
bash examples/dualgrpo_trainer/ltx2/run_ltx2_3_t2av_ar_lora_grpo.sh # LoRA
bash examples/dualgrpo_trainer/ltx2/run_ltx2_3_t2av_ar_grpo.sh # full weight

# TI2VA
bash examples/dualgrpo_trainer/ltx2/run_ltx2_3_ti2va_ar_lora_grpo.sh # LoRA
```

All LoRA recipes default to 4 GPUs, full weight recipe to 8 GPUs. Accept
`WORKSPACE`, `MODEL_PATH`, `DATA_DIR`, `OUTPUT_DIR`, `NUM_GPUS`, `ROLLOUT_TP`,
`TOTAL_TRAINING_STEPS`, and `WANDB_MODE` through environment variables. Extra
Hydra overrides can be appended to either command.

Default geometry is 256×384, 81 frames, 24 fps, 100 training steps and 5
validation steps, with three non-contiguous CPS transitions from
`[0, 10)`. Outputs land under `OUTPUT_DIR`, including checkpoints and
timestamped logs.
