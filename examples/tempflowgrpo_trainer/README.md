# TempFlow-GRPO on SD3.5-Medium

Last updated: 12/29/2026.

The recipe targets a single node with four 46 GB GPUs. Three GPUs share the
FSDP2 actor and vLLM-Omni rollout; the fourth runs the native PickScore model.
Ray assigns physical devices. `placement.devices=[0]` means the first device
**in the reward pool**, not necessarily GPU 0 on the host.

## Inputs

Run from the repository root in a GPU environment with verl-omni installed.
Use a diffusers SD3.5-Medium checkpoint, PickScore_v1 weights and the
`laion/CLIP-ViT-H-14-laion2B-s32B-b79K` processor. Set the local paths:

```bash
export MODEL_PATH=/path/to/stable-diffusion-3.5-medium
export PICKSCORE_MODEL_PATH=/path/to/PickScore_v1
export PROCESSOR_PATH=/path/to/CLIP-ViT-H-14-processor
export TRAIN_FILES=/path/to/pickscore/train.parquet
export VAL_FILES=/path/to/pickscore/test.parquet
```

Use disjoint prompt splits with at least `PROMPTS` usable training rows (six
by default). Each row needs a `data_source`, a `prompt` with a user message,
and the same text in `reward_model.ground_truth` for PickScore.
To prepare a small example from a local Pick-a-Pic SFW dataset instead:

```bash
python examples/flowgrpo_trainer/data_process/sd3_pickscore_sfw.py \
    --dataset /path/to/pickapic-sfw --output-dir "$PWD/data/pickscore" \
    --train-size 96 --test-size 12 --num-proc 1
export TRAIN_FILES="$PWD/data/pickscore/train.parquet"
export VAL_FILES="$PWD/data/pickscore/test.parquet"
```

The preparation script names DiNa-LRM in `metadata.json`. This launcher reads
only the parquet files and selects PickScore in the reward configuration.

## Run

First run two cheap training rounds with one prompt and one optimizer update
per round. Then start a fresh run and compare the same 12 validation prompts
before training and after ten full rounds (20 optimizer updates):

```bash
recipe=examples/tempflowgrpo_trainer/sd35/run_sd35_pickscore.sh
STEPS=2 PROMPTS=1 MINI_BATCH=1 MICRO_BATCH=2 MAX_NUM_SEQS=4 AGENT_WORKERS=1 \
    VAL_BEFORE=false TEST_FREQ=-1 bash "$recipe"
STEPS=10 VAL_BEFORE=true TEST_FREQ=10 VAL_SAMPLES=12 bash "$recipe"
```

By default, each round generates **6 prompts × 24 images = 144 images**.
Each of the two optimizer updates uses 72 images, split across three actor
ranks. Each rank processes 24 images in three microbatches of eight.

| Variable | Default | Meaning |
| --- | ---: | --- |
| `STEPS` | 10 | Training rounds |
| `PROMPTS` | 6 | Prompts sampled per round |
| `MINI_BATCH` | 3 | Prompt-equivalents per optimizer update |
| `MICRO_BATCH` | 8 | Images per GPU for actor, old-policy and reference passes |
| `MAX_NUM_SEQS` | 16 | Concurrent requests per rollout replica |
| `AGENT_WORKERS` | 3 | Workers dispatching prompts |

Append `actor_rollout_ref.rollout.seed_group_size=4` for six initial seeds with
four branches each. The size is an integer of at least two that divides `rollout.n`
(24 here).

Choose `MINI_BATCH` to divide `PROMPTS` and `MICRO_BATCH` to divide
`MINI_BATCH * 24 / 3` to avoid padding or uneven splits. If memory is tight,
lower `MICRO_BATCH` for training or `MAX_NUM_SEQS` for generation.

The launcher logs to the console and neither resumes nor saves by default.
Set `OUTPUT_DIR` and append `trainer.save_freq=10` to keep a checkpoint.
Append `--cfg job --resolve` to inspect the configuration without starting Ray.

## What to check

- Expect 24 images per prompt (`critic/rewards/group_size`). This metric counts
  rows, not seed groups. Each prompt has four initial seeds with six branches
  each. Each seed group draws its own branching step; draws may coincide.
- Check finite rewards, gradients and KL.
- Compare the validation reward in `val-core` before and after training. The
  reward is the unscaled PickScore logit (`score_divisor=1`), not a probability.
  A 12-prompt check is a functional test, not evidence of a quality gain.

This is a small-run configuration, not a reproduction of the paper's benchmark.
It keeps the 4-by-6 grouping and PickScore KL coefficient 0.001 but uses six
prompts per round instead of 48. It uses 512-pixel images, LoRA rank 32/alpha 64,
10 denoising steps per training image, 50 deterministic validation steps,
guidance 1.0 and training noise 0.8. See the
[algorithm](../../docs/algo/tempflowgrpo.md) for the sampled time average.
