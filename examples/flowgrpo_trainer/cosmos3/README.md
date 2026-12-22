# Train Cosmos3 with FlowGRPO (V1 Sync Trainer)

Last updated: 12/24/2026

Online LoRA FlowGRPO recipes for NVIDIA Cosmos3 visual world models covering
Text-to-Image (T2I) and first-frame Image-to-Video (I2V) through the shared
`verl_omni/pipelines/cosmos3_flow_grpo/` adapter package.

> **Checkpoint license notice:** Hugging Face Cosmos3 checkpoints are governed
> by NVIDIA's model license terms rather than `verl-omni`'s Apache-2.0 license.
> Review and accept the applicable model license terms before downloading weights.

## Support Matrix

| Checkpoint | Params | T2I | First-Frame I2V | Status |
| --- | ---: | --- | --- | --- |
| `nvidia/Cosmos3-Edge` | 4B | `512x512`, `shift=3.0`, `sde` | `480x832`, `shift=12.0`, `cps` | T2I & First-Frame I2V converged (4x B200: 120-step T2I, 60-step I2V) |
| `nvidia/Cosmos3-Nano` | 16B | `1024x1024`, `shift=3.0`, `sde` | `480x832` (`720x1280` parity verified), `shift=10.0`, `cps` | T2I & First-Frame I2V converged (4x B200: 80-step T2I, 60-step I2V) |
| `nvidia/Cosmos3-Super-Text2Image` | 64B | `1024x1024`, `shift=3.0`, `sde` | Unsupported (rejected) | Pending qualification |
| `nvidia/Cosmos3-Super` | 64B | `1024x1024`, `shift=3.0`, `sde` | `720x1280`, `shift=10.0`, `cps` | Pending qualification |
| `nvidia/Cosmos3-Super-Image2Video` | 64B | Unsupported (rejected) | `480x832`, `base_fps=16`, `shift=5.0` | Pending qualification |

Distilled `4Step` checkpoints and quantized `*-FP8` variants are intentionally
rejected at capability-inspection time.

## Data Preparation

### T2I (Pick-a-Pic v1 SFW / Flow-GRPO text splits)

```bash
export WORKSPACE="${WORKSPACE:-$HOME}"
python3 examples/flowgrpo_trainer/data_process/cosmos3_t2i.py \
    --output-dir "$WORKSPACE/data/pickapic_v1/cosmos3_t2i" \
    --train-size 4096 \
    --validation-size 128
```

To use local `train.txt` and `test.txt` prompt files instead of the Hugging Face
Pick-a-Pic dataset, pass `--input-dir /path/to/prompts`. Pass `--ocr` to extract
double-quoted target text into `reward_model.ground_truth` (`ability="ocr"`,
default `data_source="flow_grpo/ocr"`) for `genrm_ocr` evaluation.

### First-Frame I2V (JSONL with condition images)

Each JSONL line provides `prompt` and `image` (path relative to `--input-dir`).
Negative prompts stay text-only (no `<image>` placeholder).

```bash
export WORKSPACE="${WORKSPACE:-$HOME}"
python3 examples/flowgrpo_trainer/data_process/cosmos3_i2v.py \
    --input-dir "$WORKSPACE/data/cosmos3_i2v_raw" \
    --output-dir "$WORKSPACE/data/cosmos3_i2v"
```

## Launch

### Cosmos3-Edge (4B) T2I with PickScore

Default launcher settings match the verified 120-step 4x B200 convergence run
(`512x512`, `batch=8`, `n=16`, `lora_rank=64`, `lora_alpha=64`, `lora_dtype=float32`,
`global_std=False`, `kl_loss_coef=0.01`):

```bash
MODEL_PATH=/path/to/Cosmos3-Edge \
    bash examples/flowgrpo_trainer/cosmos3/run_cosmos3_edge_t2i_pickscore_lora_v1.sh
```

For single-GPU (`1x 80 GB`) runs, enable FSDP offloading:

```bash
NUM_GPUS=1 PARAM_OFFLOAD=True OPTIMIZER_OFFLOAD=True \
MODEL_PATH=/path/to/Cosmos3-Edge \
    bash examples/flowgrpo_trainer/cosmos3/run_cosmos3_edge_t2i_pickscore_lora_v1.sh
```

### Cosmos3-Edge (4B) First-Frame I2V with VideoAlign

Default launcher settings match the verified 60-step 4x B200 convergence run
(`480x832`, 25 frames @ 24 fps, `batch=8`, `n=12`, `lora_rank=64`, `lora_alpha=128`,
`lora_dtype=float32`, `global_std=True`, cosine `lr=8e-5`, `kl_loss_coef=0.0008`,
`sde_type=cps`, contiguous `sde_window_range="[2,10]"`). Download
`KlingTeam/VideoReward` (providing `checkpoint-11352/model.pth`) and
`Qwen/Qwen2-VL-2B-Instruct`, then run:

```bash
MODEL_PATH=/path/to/Cosmos3-Edge \
VIDEOALIGN_MODEL_PATH=/path/to/VideoReward/checkpoint-11352/model.pth \
VIDEOALIGN_BASE_MODEL_PATH=/path/to/Qwen2-VL-2B-Instruct \
    bash examples/flowgrpo_trainer/cosmos3/run_cosmos3_edge_i2v_videoalign_lora_v1.sh
```

On 180 GB B200 GPUs you may pass `ENABLE_GRADIENT_CHECKPOINTING=False` (`34.23 GiB`
peak VRAM per GPU). On a single 80 GB GPU, pass `NUM_GPUS=1 VIDEOALIGN_DEVICES=[0]
PARAM_OFFLOAD=True OPTIMIZER_OFFLOAD=True`.

### Cosmos3-Nano (16B) T2I with PickScore

Default launcher settings match the verified 80-step 4x B200 convergence run
(`1024x1024`, `batch=8`, `n=16`, `lora_rank=64`, `lora_alpha=128`,
`lora_dtype=float32`, cosine `lr=2e-4`, `min_lr_ratio=0.25`, `kl_loss_coef=0.002`,
`global_std=False`, `FSDP_SIZE=1`, `ENABLE_GRADIENT_CHECKPOINTING=False`, 4-GPU
PickScore):

```bash
MODEL_PATH=/path/to/Cosmos3-Nano \
    bash examples/flowgrpo_trainer/cosmos3/run_cosmos3_nano_t2i_pickscore_lora_v1.sh
```

On 4x 80 GB GPUs, enable FSDP sharding and gradient checkpointing (`~47.7 GiB`
steady-state VRAM):

```bash
FSDP_SIZE=4 RESHARD_AFTER_FORWARD=True ENABLE_GRADIENT_CHECKPOINTING=True \
MODEL_PATH=/path/to/Cosmos3-Nano \
    bash examples/flowgrpo_trainer/cosmos3/run_cosmos3_nano_t2i_pickscore_lora_v1.sh
```

### Cosmos3-Nano (16B) First-Frame I2V with VideoAlign

Default launcher settings match the verified 60-step 4x B200 convergence run
(`480x832`, 25 frames @ 24 fps, `video_flow_shift=10.0`, `batch=8`, `n=12`,
`lora_rank=64`, `lora_alpha=64`, `lora_dtype=float32`, `global_std=False`,
cosine `lr=1e-4`, `min_lr_ratio=0.2`, `kl_loss_coef=0.0005`, `sde_type=cps`,
`sde_window_range="[2,9]"`, `sde_contiguous=False`):

```bash
MODEL_PATH=/path/to/Cosmos3-Nano \
VIDEOALIGN_MODEL_PATH=/path/to/VideoReward/checkpoint-11352/model.pth \
VIDEOALIGN_BASE_MODEL_PATH=/path/to/Qwen2-VL-2B-Instruct \
    bash examples/flowgrpo_trainer/cosmos3/run_cosmos3_nano_i2v_videoalign_lora_v1.sh
```

Override `HEIGHT=720 WIDTH=1280` for 720p (snapped to `736x1280`; parity verified
at `58.01 GiB` under `FSDP_SIZE=4`). Keep `sde_window_range="[2,9]"` with
`video_flow_shift=10.0` so late-step small `std_dev_t` does not create a KL floor.

## Cosmos3-Edge (4B) Convergence & Qualitative Results

### T2I PickScore Convergence (4× NVIDIA B200 180 GB, 120 steps / 15,360 images)

Verified with `run_cosmos3_edge_t2i_pickscore_lora_v1.sh` defaults on
`CarperAI/pickapic_v1_no_images_training_sfw` (`4,096` train / `32` held-out val
prompts, 20-step deterministic ODE): held-out Val PickScore climbed monotonically
from **`0.71619 → 0.73579`** (`+0.01960` mean / `+0.03005` median, `22/32` wins)
with mean `rollout_corr/logprob_abs_diff_mean = 1.16e-4`, `0/120` nonfinite grad
steps, `71.55 s/step`, and `19.40 GiB` peak VRAM/GPU.

![Cosmos3-Edge 4B T2I PickScore convergence metrics on 4x B200](https://gist.githubusercontent.com/MarkGaox/520daf17aab75895358008d643676584/raw/0f3f8f6cbce7dece2145f12410bdc6c6a0a7933e/cosmos3_edge_b200_convergence.png)

![Cosmos3-Edge 4B T2I held-out Before vs After visual grid](https://gist.githubusercontent.com/MarkGaox/520daf17aab75895358008d643676584/raw/0f3f8f6cbce7dece2145f12410bdc6c6a0a7933e/cosmos3_edge_b200_val_grid.jpg)

### First-Frame I2V VideoAlign Convergence (4× NVIDIA B200 180 GB, 60 steps / 5,760 clips)

Verified with `run_cosmos3_edge_i2v_videoalign_lora_v1.sh` defaults
(`ENABLE_GRADIENT_CHECKPOINTING=False`) on an image-disjoint VBench-I2V split
(`436` train / `24` unseen val pairs, 20-step deterministic ODE): held-out Val
VideoAlign climbed from **`+0.92570 → +0.96891`** (`+0.04321` mean / `+0.08001`
median, `15/24` wins) with `+2.4%` richer Farneback optical flow, unchanged
`19.94 dB` Frame-0 PSNR, mean `rollout_corr/logprob_abs_diff_mean = 6.3e-5`,
`0/60` nonfinite grad steps, `137.18 s/step`, and `34.23 GiB` peak VRAM/GPU.

![Cosmos3-Edge 4B First-Frame I2V VideoAlign convergence metrics on 4x B200](https://gist.githubusercontent.com/MarkGaox/520daf17aab75895358008d643676584/raw/0f3f8f6cbce7dece2145f12410bdc6c6a0a7933e/cosmos3_edge_b200_i2v_convergence.png)

![Cosmos3-Edge 4B First-Frame I2V held-out Before vs After keyframe filmstrip](https://gist.githubusercontent.com/MarkGaox/520daf17aab75895358008d643676584/raw/0f3f8f6cbce7dece2145f12410bdc6c6a0a7933e/cosmos3_edge_b200_i2v_filmstrip.jpg)

Single-GPU `1× H100 80 GB` rollout-vs-actor parity (`native`/`TORCH_SDPA` and
`FA3`, `logprob_abs_diff <= 2.0e-4`) and a 2-step I2V VideoAlign sanity run
(`logprob_abs_diff = 1.86e-5`, `0` nonfinite grads) were also verified prior to
the 4× B200 convergence runs.

## Cosmos3-Nano (16B) Convergence & Qualification Summary

### Structural Hygiene, Parity, Sync & Resume Gates (4x NVIDIA B200 180 GB)

Verified on `nvidia/Cosmos3-Nano@2cb71cf6eccc` (`qwen3_vl_text`, 36 layers,
`hidden_size=4096`, `action_gen=True`, `sound_gen=True`):

- **Unused-head & LoRA hygiene:** `0` missing/unexpected weights across Diffusers
  and vLLM-Omni; exact `36 x 4 = 144` targeted linear modules (`61.34M` FP32 LoRA
  params, `0` leakage to `lm_head`, `action_proj_*`, or `audio_proj_*`); Qwen3-VL
  152k chat-template framing matches bit-for-bit across `prepare_cosmos3_prompt`
  and direct rollout tokenization.
- **Zero-update rollout vs. actor parity (`native` / `TORCH_SDPA`):**
  - T2I `1024x1024` (`shift=3.0`, `sde`, `CFG=5.0`): `|Δlp| = 0.000062–0.000187`,
    `ppl_ratio <= 1.000187`, `0` nonfinite (`41.79 GiB` @ `FSDP=4`; `~63 GiB` @ `FSDP=1`).
  - I2V `720x1280` (`736x1280` snapped, 25f @ 24 fps, `shift=10.0`, `cps`, `CFG=6.0`):
    `|Δlp| = 0.000028–0.000243`, `ppl_ratio <= 1.000243`, Frame-0 PSNR `21.52 dB`,
    `58.01 GiB` @ `FSDP=4`.
- **LoRA weight sync & checkpoint save/restore:** Overwrite and zero-restore
  diffs `0.00000000` (`0/24` frozen params changed); fresh resume from saved LoRA +
  optimizer checkpoint reproduces Step-3 deterministic ODE pixels and scores to `0.0000`.

### T2I PickScore Convergence (`1024x1024`, 4x NVIDIA B200 180 GB, 80 steps / 10,240 images)

Verified with `run_cosmos3_nano_t2i_pickscore_lora_v1.sh` defaults on the identical
`CarperAI/pickapic_v1_no_images_training_sfw` split (`4,096` train / `32` held-out
val prompts, `seed=42`, `yuvalkirstain/PickScore_v1`):

| Metric | Step 0 / Early | Step 80 | Aggregate / Notes |
| --- | ---: | ---: | --- |
| Held-out Val PickScore Mean (32 prompts, 20-step ODE) | `0.79043` | **`0.80148`** | **`+0.01105`** (`21 / 32` wins vs. step 0; L1 `16.95/255`) |
| Re-Scored JPEG Mean vs. 35-Step Native UniPC Karras | `0.78547` (ODE) / `0.79110` (35-step UniPC) | **`0.79604`** | Surpasses 35-step Native UniPC Karras by **`+0.00494`** in 20 steps |
| `rollout_corr/logprob_abs_diff_mean` & `ppl_ratio` | `0.000185` / `1.000185` | `0.001600` / `1.001604` | Mean **`0.000353`** (max `0.001600`), **`0 / 80`** nonfinite |
| `actor/grad_norm` & `actor/kl_loss` | `0.00103` / `0.0` | `0.00616` / `0.000183` | Mean `grad_norm 0.00141`, mean `kl_loss 0.000055` |
| Final LoRA Spectral Norm (`s_max`, 144 modules) | `0.0000` | Median `0.5191` (max `1.5915`) | Bounded across all 36 layers (`s_max/frob = 0.50–0.55`) |
| Throughput & Peak VRAM | — | — | **`101.51 s/step`** (`1.49x` faster than `FSDP=4`), **`79.06 GiB / 179.06 GiB`** per GPU |

*(Pretrained OCR probe on 16 unseen `yifan123/flow_grpo/dataset/ocr` prompts with
`Qwen/Qwen3-VL-8B-Instruct`: 20-step vLLM-Omni ODE scored `0.1424` vs. `0.1230`
for 20-step and `0.1762` for 35-step Native UniPC Karras — `0/16 >= 0.5` — confirming
zero adapter gap while pretrained Nano lacks legible English typography for OCR RL.)*

### First-Frame I2V VideoAlign Convergence (`480x832`, 25f, 4x NVIDIA B200 180 GB, 60 steps / 5,760 clips)

Verified with `run_cosmos3_nano_i2v_videoalign_lora_v1.sh` defaults on the identical
image-disjoint VBench-I2V split (`436` train / `24` unseen val pairs, `seed=42`,
calibrated `KlingTeam/VideoReward`):

| Metric | Step 0 / Early | Step 40 (Peak) / Step 60 (Final) | Aggregate / Notes |
| --- | ---: | ---: | --- |
| Held-out Val VideoAlign Mean (24 unseen prompts, 20-step ODE) | `+0.97495` | **`+1.00327`** (s40) / **`+0.98643`** (s60) | **`+0.02832`** peak / **`+0.01148`** final (`14/24` wins at s40, med `+0.047`) |
| Offline H.264 Decomposed `MQ_z` (Motion Quality) | `+1.1237` | `+1.1048` (s40) / **`+1.1568`** (s60) | **`+0.033`** motion quality gain even after H.264 re-encoding |
| Motion Anti-Hacking (Farneback Flow / Frame-0 PSNR) | `1.909` / `19.93 dB` | `2.069` (`+8.3%`) / **`2.235` (`+17.0%`)**; **`19.93 dB`** | Consecutive-frame L1 `+9.5%`, `0.00 dB` first-frame drift |
| `rollout_corr/logprob_abs_diff_mean` & `ppl_ratio` | `0.000154` / `1.000154` | `0.000150` / `1.000149` (s60) | Mean **`0.000146`** (max `0.000265`), **`0 / 60`** nonfinite |
| Final LoRA Spectral Norm (`s_max`, 144 modules) | `0.0000` | Median `0.1231` (max `0.3949`) | Cleanly bounded across all 36 layers |
| Throughput & Peak VRAM | — | — | **`211.45 s/step`**, **`75.11 GiB / 179.06 GiB`** per GPU |

## Key Architecture Notes

- **Local checkpoint required:** Load `nvidia/Cosmos3-Edge` or `nvidia/Cosmos3-Nano` from a local path so `text_tokenizer/chat_template.jinja` resolves properly.
- **FP32 LoRA:** Keep `actor_rollout_ref.model.lora_dtype=float32` to prevent BF16 ratcheting and preserve rollout-to-actor parity.
- **Unbatched forward (`B=1`):** `Cosmos3OmniTransformer` requires `ppo_micro_batch_size_per_gpu=1` and `ulysses_sequence_parallel_size=1`.
- **Generation-only LoRA:** Restrict `target_modules` to `['add_q_proj', 'add_k_proj', 'add_v_proj', 'to_add_out']` to exclude frozen understanding layers and the `relu2` MLP (no `gate_proj`).
- **Attention backend:** Default to `attn_backend=native` + `rollout_attn_backend=TORCH_SDPA` (required on Blackwell `sm_100`/B200). Hopper (`sm_90`) can override to `_flash_3_varlen_hub` + `FLASH_ATTN_3_HUB`.
- **FSDP2 `no_sync` with `fsdp_size=1`:** Keep `actor_rollout_ref.actor.use_no_sync_for_gradient_accumulation=False` when running unsharded `fsdp_size=1` on models with unused sound/action heads (`Cosmos3-Nano` / `Cosmos3-Super`).
