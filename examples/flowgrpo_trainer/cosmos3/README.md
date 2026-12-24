# Train Cosmos3 with FlowGRPO (V1 Sync Trainer)

Last updated: 12/23/2026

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
| `nvidia/Cosmos3-Nano` | 16B | `1024x1024`, `shift=3.0`, `sde` | `720x1280`, `shift=10.0`, `cps` | Pending qualification |
| `nvidia/Cosmos3-Super-Text2Image` | 64B | `1024x1024`, `shift=3.0`, `sde` | Unsupported (rejected) | Pending qualification |
| `nvidia/Cosmos3-Super` | 64B | `1024x1024`, `shift=3.0`, `sde` | `720x1280`, `shift=10.0`, `cps` | Pending qualification |
| `nvidia/Cosmos3-Super-Image2Video` | 64B | Unsupported (rejected) | `480x832`, `base_fps=16`, `shift=5.0` | Pending qualification |

Distilled `4Step` checkpoints and quantized `*-FP8` variants are intentionally
rejected at capability-inspection time.

## Data Preparation

### T2I (Pick-a-Pic v1 SFW / Flow-GRPO text splits)

```bash
python3 examples/flowgrpo_trainer/data_process/cosmos3_t2i.py \
    --output-dir "$WORKSPACE/data/pickapic_v1/cosmos3_t2i" \
    --train-size 4096 \
    --validation-size 128
```

To use local `train.txt` and `test.txt` prompt files instead of the Hugging Face
Pick-a-Pic dataset, pass `--input-dir /path/to/prompts`.

### First-Frame I2V (JSONL with condition images)

Each JSONL line provides `prompt` and `image` (path relative to `--input-dir`).
Negative prompts stay text-only (no `<image>` placeholder).

```bash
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

## Cosmos3-Edge (4B) Convergence & Qualification Summary

### T2I PickScore Convergence (4x NVIDIA B200 180 GB, 120 steps / 15,360 images)

Verified with `run_cosmos3_edge_t2i_pickscore_lora_v1.sh` defaults on
`CarperAI/pickapic_v1_no_images_training_sfw` (`4,096` train / `128` val, `seed=42`,
`yuvalkirstain/PickScore_v1`, `ATTN_BACKEND=native`, `ROLLOUT_ATTN_BACKEND=TORCH_SDPA`,
`fsdp_size=1`, `reshard_after_forward=False`):

| Metric | Step 0 / Early | Step 120 | Aggregate / Notes |
| --- | ---: | ---: | --- |
| Held-out Val PickScore Mean (32 prompts, 20-step ODE) | `0.71619` | **`0.73579`** | **`+0.01960`** (monotonic peak at step 120) |
| Held-out Val PickScore Median (32 prompts) | `0.70565` | **`0.73570`** | **`+0.03005`** (`22 / 32` prompts improved) |
| Train PickScore (10-step MA, 128 imgs/step) | `0.6950` (s3) | `0.7271` | First-10 `0.7064` → last-10 `0.7271` (`+0.0207`, peak `0.7377`) |
| `rollout_corr/logprob_abs_diff_mean` | `0.000114` (s1) | `0.000057` | Mean **`0.000116`**, max **`0.000229`** |
| `rollout_corr/ppl_ratio` | `1.000114` (s1) | `1.000052` | Mean **`1.000111`**, max **`1.000225`** |
| `actor/grad_norm` & nonfinite steps | `0.00072` (s1) | `0.00048` | Mean `0.000816`, max `0.002654`, **`0 / 120`** nonfinite |
| `critic/rewards/std_mean` (`N=16`) | `0.0188` | `0.0158` | Mean `0.0210` (no diversity collapse) |
| Throughput & Peak VRAM | — | — | **`71.55 s/step`** (`2h 28m` total), **`19.40 GiB / 179.06 GiB`** per GPU |

### First-Frame I2V VideoAlign Convergence (4x NVIDIA B200 180 GB, 60 steps / 5,760 clips)

Verified with `run_cosmos3_edge_i2v_videoalign_lora_v1.sh` defaults
(`ENABLE_GRADIENT_CHECKPOINTING=False`) on an image-disjoint VBench-I2V split
(`436` train / `24` unseen val pairs, `seed=42`, `KlingTeam/VideoReward` calibrated
`means=[3.6757, 1.1646, 2.8105]`, `stds=[2.2476, 1.3811, 2.5121]`,
`weights=[0.34, 0.33, 0.33]`, `ATTN_BACKEND=native`, `ROLLOUT_ATTN_BACKEND=TORCH_SDPA`):

| Metric | Step 0 / Early | Step 60 | Aggregate / Notes |
| --- | ---: | ---: | --- |
| Held-out Val VideoAlign Mean (24 unseen prompts, 20-step ODE) | `+0.92570` | **`+0.96891`** | **`+0.04321`** (peak at step 60; `2.92x` un-tuned `cps` baseline) |
| Held-out Val VideoAlign Median (24 unseen prompts) | `+0.77802` | **`+0.85803`** | **`+0.08001`** (`15 / 24` wins at s60; up to `17 / 24` at s50) |
| Train VideoAlign (96 clips/step, 10-step MA) | `+0.7543` (s1–10) | **`+0.8401`** (s51–60) | **`+0.0858`** (`Epoch 0 +0.8311 → Epoch 1 +0.8610`) |
| Offline Decomposed `MQ_z` / `TA_z` / `VQ_z` (`.mp4` re-scored) | `+0.831 / +0.726 / +0.441` | **`+0.889 / +0.758 / +0.404`** | `ΔMQ +0.058`, `ΔTA +0.033`; zero artifact collapse |
| Motion Anti-Hacking (Farneback Flow / Frame-0 PSNR) | `1.676` / `19.94 dB` | **`1.717`** / **`19.94 dB`** | **`+2.4%` richer motion**, `0.00 dB` first-frame drift |
| `rollout_corr/logprob_abs_diff_mean` & `ppl_ratio` | `0.000009` / `1.000009` | `0.000052` / `1.000052` | Mean **`0.000063`** (max `0.000195`), `ppl_ratio` mean `1.000062` |
| `critic/rewards/std_mean` (`N=12`) & nonfinite steps | `0.1091` / `0` | `0.1158` / `0` | Mean `0.1103` (`0%` zero-std), **`0 / 60`** nonfinite |
| Final LoRA Spectral Norm (`s_max`) | `0.0000` | Mean `0.0849` (max `0.1303`) | Balanced across all 112 M1 allowlist modules |
| Throughput & Peak VRAM | — | — | **`137.18 s/step`** (`~2h 20m` total), **`34.23 GiB / 179.06 GiB`** per GPU |

### Parity & Early Qualification (1x NVIDIA H100 80 GB)

Verified on `nvidia/Cosmos3-Edge@09e9b1216e26`:

- **Zero-update rollout vs. actor parity (`TORCH_SDPA` / `native`):**
  - T2I (`640x640`, 16 steps, `shift=3.0`, `cfg=5.0`): `mean_abs_lp_diff = 2.01e-4`,
    all 224 LoRA tensors nonzero finite grads, 0 frozen grads, bit-exact incremental `load_weights`.
  - I2V (`480x832`, 25 frames @ 24 FPS, 10 steps, `shift=12.0`, `cfg=6.0`, `cps`):
    `mean_abs_lp_diff = 1.48e-4`, ratio `[0.999196, 1.000001]`.
- **FA3 parity (`FLASH_ATTN_3_HUB` / `_flash_3_varlen_hub`):**
  - T2I `mean_abs_lp_diff = 1.89e-4`; I2V `mean_abs_lp_diff = 1.54e-4`.
- **I2V VideoAlign V1 sync FlowGRPO sanity (`480x832`, 25 frames @ 24 FPS, `batch=2`, `n=2`, 2 steps):**
  - Motion sanity (`KlingTeam/VideoReward`): generated 25f `(VQ=5.817, MQ=5.622, TA=4.009)` vs.
    static-repeat `(VQ=6.393, MQ=5.342, TA=3.196)` and shuffled-frames `(VQ=6.040, MQ=5.653, TA=3.733)`.
  - Step-2 post-LoRA-sync parity: `logprob_abs_diff_mean = 1.86e-5`, `ppl_ratio = 1.000019`,
    `nonfinite_grad_steps = 0`, `44.96 s/step`.

## Key Architecture Notes

- **Local checkpoint & tokenizer path:** Download `nvidia/Cosmos3-Edge` to a
  local directory (`MODEL_PATH`, default `$WORKSPACE/models/Cosmos3-Edge`) so
  `TOKENIZER_PATH` (default `$MODEL_PATH/text_tokenizer`) resolves
  `chat_template.jinja` cleanly.
- **FP32 LoRA master weights:** Keep `actor_rollout_ref.model.lora_dtype=float32`
  to prevent BF16 LoRA ratcheting and preserve rollout-to-actor parity alongside
  Cosmos3's `_keep_in_fp32_modules=["time_embedder"]` (`lora_alpha=64, lr=1e-4`
  for T2I SDE; `lora_alpha=128, lr=8e-5, global_std=True` for I2V CPS keep
  effective `ΔW` spectral norm in the `~0.085–0.09` trust region).
- **Unbatched Diffusers replay:** `Cosmos3OmniTransformer` expects unbatched
  `B=1` inputs; keep `ppo_micro_batch_size_per_gpu=1` and
  `ulysses_sequence_parallel_size=1`.
- **Generation-only LoRA targets:** Restrict `target_modules` to
  `['add_q_proj', 'add_k_proj', 'add_v_proj', 'to_add_out']` and set
  `fsdp_layer_prefixes="['layers.']"` so LoRA never attaches to frozen
  understanding projections or `Edge`'s `relu2` MLP (which has no `gate_proj`).
- **Attention pairing:** Recipes default to `attn_backend=native` paired with
  `rollout_attn_backend=TORCH_SDPA` for deterministic parity. Hopper (`sm_90`)
  runs may override to `attn_backend=_flash_3_varlen_hub` +
  `rollout_attn_backend=FLASH_ATTN_3_HUB`; Blackwell (`sm_100` / B200) runs
  must use `attn_backend=native` + `rollout_attn_backend=TORCH_SDPA`.
