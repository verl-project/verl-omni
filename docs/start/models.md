# Supported Models

Last updated: 01/01/2027.

VeRL-Omni supports RL post-training for generative models across image, video,
audio, and omni modalities. This page catalogues every model with a ready-to-run
example, its architecture and pipeline details, supported trainers, and hardware
requirements.

> **The V1 trainer is the default since v0.3.0.** Scripts named `*_v1.sh`
> (diffusion, entrypoint `main_diffusion_v1`) and online omni training
> (`main_omni`) run the V1 trainer (TransferQueue + ReplayBuffer). The
> remaining CUDA v0 launchers and the `main_diffusion` entrypoint are
> **deprecated** and emit a `DeprecationWarning` until their V1 port lands
> ([#389](https://github.com/verl-project/verl-omni/issues/389)); those
> scripts pin `trainer.use_v1=false` explicitly. Offline DPO
> recipes (SD3.5 diffusion DPO, Qwen3-Omni offline DPO) stay on the v0 trainer
> by design. See {doc}`diffusion_v1` for the V1 guide and the migration recipe.

---

## Diffusion Image Models

### Qwen-Image

| Property | Detail |
|----------|--------|
| **Hugging Face ID** | `Qwen/Qwen-Image` |
| **Architecture** | MM-DiT (Multi-Modal Diffusion Transformer) with joint image-text attention |
| **Modality** | Text → Image |
| **Pipeline** | Flow-matching with True CFG and distilled guidance embedding |
| **Text encoder** | Qwen2-style tokenizer + T5-style encoder |
| **Resolution** | Variable (512×512, 1024×1024) |

**Supported trainers:**

| Trainer | Example script | GPU config |
|---------|---------------|------------|
| Flow-GRPO (LoRA, V1 sync — default) | `examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_v1.sh` | 4×GPU |
| Flow-GRPO (full) | `examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr.sh` | 4×H200 |
| Flow-GRPO (async) | `examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_async_reward.sh` | 5×GPU |
| Flow-GRPO (multi-node) | `examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_multi_node.sh` | 2×4 GPU |
| Flow-GRPO (SP=2) | `examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_sp2.sh` | 4×GPU |
| Flow-GRPO (rollout-corr) | `examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_rollout_corr.sh` | 4×GPU |
| Flow-GRPO (VeOmni) | `examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_veomni.sh` | 64×H100 |
| Flow-GRPO (NPU) | `examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_npu.sh` | 8×NPU |
| Flow-DPPO | `examples/flowdppo_trainer/qwen_image/run_qwen_image_ocr_lora.sh` | 4×GPU |
| GRPO-Guard | `examples/grpoguard_trainer/qwen_image/run_qwen_image_ocr_lora.sh` | 4×GPU |
| Mix-GRPO | `examples/mixgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_mixgrpo.sh` | 4×GPU |
| Diffusion-DPO (V1 sync — default) | `examples/dpo_trainer/qwen_image/run_qwen_image_online_dpo_lora_v1.sh` | 4×GPU |
| DiffusionNFT (V1 sync — default) | `examples/diffusionnft_trainer/qwen_image/run_qwen_image_ocr_lora_v1.sh` | 4×GPU |
| [DiffusionART](../algo/diffusionart.md) (LoRA, V1 sync; GPU smoke e2e) | `examples/diffusionart_trainer/qwen_image/run_qwen_image_ocr_lora.sh` | 4×GPU (planned) |
| [DualGRPO](../algo/dualgrpo.md) (V1 sync LoRA joint, GPU smoke e2e; v0 full-weight AR-only and joint async reward) | `examples/dualgrpo_trainer/qwen_image/run_qwen_image_lora_v1.sh`; v0 `run_qwen_image_ar_grpo.sh`, `run_qwen_image_async_reward.sh` | V1 LoRA / v0 AR-only: 4×GPU; v0 async reward: 6×GPU (4 actor/rollout + 2 async reward); LoRA smoke: 4×GPU |

**Reward model:** `Qwen/Qwen3-VL-8B-Instruct` (OCR VLM judge, TP=4 colocated).
DualGRPO joint training scores the DiT with
`CodeGoat24/UnifiedReward-2.0-qwen3vl-2b` (V1 LoRA) or
`CodeGoat24/UnifiedReward-2.0-qwen3vl-8b` (v0 async reward) and reads PickScore
for the text encoder; see the [DualGRPO recipe](../examples/dualgrpo_trainer.md).

### Qwen-Image-Edit

| Property | Detail |
|----------|--------|
| **Hugging Face ID** | `Qwen/Qwen-Image-Edit-2511` |
| **Architecture** | MM-DiT (same family as Qwen-Image) with concat-conditioned I2I — denoise-target latent plus condition-image latent on the image stream |
| **Modality** | Text + Image → Image (I2I / image edit) |
| **Pipeline** | Flow-matching with True CFG; registered as `QwenImageEditPlusPipeline` |
| **Text encoder** | Qwen2.5-VL vision-language encoder (edit instruction + condition image) |
| **Default resolution** | 512×512 (square in the example recipe) |
| **Condition images** | Exactly one per sample; condition aspect ratio must match the target output |

The training adapter is `QwenImageEditPlusFlowGRPO` (`DiffusionI2IModelBase` +
Qwen-Image T2I helpers). Rollout uses vLLM-Omni
`QwenImageEditPlusPipelineWithLogProb`. A replacement checkpoint must set
`model_index.json::_class_name` to `QwenImageEditPlusPipeline`. The older
`QwenImageEditPipeline` architecture is not supported.

For dataset layout, launch overrides, and sequence-parallel constraints, see
[Examples - Qwen-Image-Edit-2511 FlowGRPO training](../examples/qwen_image_edit/flowgrpo_trainer_qwen_image_edit.md).

**Supported trainers:**

| Trainer | Example script | GPU config |
|---------|---------------|------------|
| Flow-GRPO (LoRA, V1 sync) | `examples/flowgrpo_trainer/qwen_image_edit/run_qwen_image_edit_lora_v1.sh` | 8×GPU |
| Flow-GRPO (LoRA) | `examples/flowgrpo_trainer/qwen_image_edit/run_qwen_image_edit_lora.sh` | 8×GPU |
| Flow-GRPO (LoRA, V1 sync, NPU) | `examples/flowgrpo_trainer/qwen_image_edit/run_qwen_image_edit_lora_v1_npu.sh` | 16×NPU |

**Reward model:** PickScore (`yuvalkirstain/PickScore_v1`) — CLIP preference
scorer, async workers (default 4). PickScore measures instruction/image
alignment and does not directly enforce source-image preservation.

### Qwen-Image 2.1

| Property | Detail |
|----------|--------|
| **Hugging Face ID** | [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) |
| **Modality** | Text → Image and Text + Image → Image |
| **Trainer** | DiffusionNFT LoRA (V1 sync, FSDP2) |
| **Condition images** | Zero for text-to-image or one to four ordered references for editing |
| **Reward** | Qwen3-VL OCR judge for text rendering, PickScore for editing |
| **Example** | [Qwen-Image 2.1 DiffusionNFT training](../examples/qwen_image_21/diffusionnft_trainer_qwen_image_21.md) |

### Stable Diffusion 3.5 Medium

| Property | Detail |
|----------|--------|
| **Hugging Face ID** | `stabilityai/stable-diffusion-3.5-medium` |
| **Architecture** | MM-DiT with dual CLIP + T5 text encoders |
| **Modality** | Text → Image |
| **Pipeline** | Flow-matching (distilled guidance only, no True CFG) |
| **Text encoder** | CLIP-L, CLIP-G, T5-XXL |
| **Default resolution** | 384×384 |
| **Chat template** | Custom — extracts raw user content only (no system prompt) |

**Supported trainers:**

| Trainer | Example script | GPU config |
|---------|---------------|------------|
| Flow-GRPO (LoRA, V1 sync — default) | `examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh` | 3×GPU (2 actor+rollout, 1 reward) |
| Flow-GRPO (DiNa-LRM) | `examples/flowgrpo_trainer/sd35/run_sd35_medium_drm_lora.sh` | 8×GPU (7 actor+rollout, 1 latent-reward server) |
| Diffusion-DPO (offline, v0 by design) | `examples/dpo_trainer/sd35/run_sd35_medium_offline_dpo_lora.sh` | 3×GPU |
| [DiffusionOPD](../algo/diffusion_opd.md) (single teacher, OCR) | `examples/diffusionopd_trainer/sd35/run_sd35_medium_ocr_distill.sh` | 3×GPU (2 actor+rollout+teacher, 1 reward) |
| [DiffusionOPD](../algo/diffusion_opd.md) (multi-teacher / MOPD) | `examples/diffusionopd_trainer/sd35/run_sd35_medium_mopd_distill.sh` | 3×GPU (2 actor+rollout+teachers, 1 reward) |
| [DanceOPD](../algo/danceopd.md) (multi-teacher, one per step) | `examples/danceopd_trainer/sd35/run_sd35_medium_danceopd.sh` | 3×GPU (2 actor+rollout+teachers, 1 reward) |
| [CRD](../algo/crd.md) (SD3.5-Medium LoRA, V1 sync) | `examples/crd_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh` | 2×GPU (1 actor/rollout, 1 reward) |
| [DGPO](../algo/dgpo.md) (LoRA, V1 sync) | `examples/dgpo_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh` | 3×GPU (2 actor+rollout, 1 reward) |
| [AWM](../algo/awm.md) (Medium LoRA, V1 sync) | `examples/awm_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh` | 3×GPU (2 actor+rollout, 1 reward) |

**Reward model:** `Qwen/Qwen2.5-VL-3B-Instruct` (OCR VLM judge, TP=1, dedicated pool) for Flow-GRPO OCR, DGPO and DiffusionOPD. The DiNa-LRM recipe scores clean latents over HTTP instead of decoding images; see [SD3.5 FlowGRPO with a latent reward model](../examples/flowgrpo_trainer_sd35_drm.md). DiffusionOPD monitors OCR (and PickScore on the mixed-task recipe) but does not put those scores in the loss — see [Diffusion On-Policy Distillation](../algo/diffusion_opd.md).

### Boogu-Image

| Property | Detail |
|----------|--------|
| **Hugging Face ID** | `Boogu/Boogu-Image-0.1-Base` (text-to-image) and `Boogu/Boogu-Image-0.1-Edit` (image editing) |
| **Architecture** | Double/single-stream DiT; both checkpoints share the `BooguImagePipeline` architecture, so a single adapter pair serves both |
| **Modality** | Text → Image (Base); Text + Image → Image (Edit) |
| **Pipeline** | Flow-matching; a run is T2I or Edit depending on whether the dataset carries condition images |
| **Text encoder** | Qwen3-VL |
| **Dependency** | The `boogu-image` package must be importable on trainer workers (`transformer_boogu.py` re-exports from it); rollout does not need it |

The Turbo variants (`BooguImageTurboPipeline`, 4-step Decoupled-DMD) are out
of scope until vLLM-Omni supports that pipeline class. For data prep and the
template quirk that must not be "fixed", see
[Examples - Boogu-Image FlowGRPO](../examples/boogu_image/flowgrpo_trainer_boogu_image.md)
and
[Examples - Boogu-Image DiffusionNFT](../examples/boogu_image/diffusionnft_trainer_boogu_image.md).

**Supported trainers:**

| Trainer | Example script | GPU config |
|---------|---------------|------------|
| Flow-GRPO (LoRA, OCR, V1 sync) | `examples/flowgrpo_trainer/boogu_image/run_boogu_image_ocr_lora_v1.sh` | 4×GPU |
| Flow-GRPO (LoRA, OCR, v0) | `examples/flowgrpo_trainer/boogu_image/run_boogu_image_ocr_lora.sh` | 4×GPU |
| DiffusionNFT (LoRA, OCR) | `examples/diffusionnft_trainer/boogu_image/run_boogu_image_ocr_lora.sh` | 4×GPU |
| DiffusionNFT (LoRA, Edit) | `examples/diffusionnft_trainer/boogu_image/run_boogu_image_edit_lora.sh` | 4×GPU |
| DiffusionNFT (LoRA, Pick-a-Pic, V1 sync) | `examples/diffusionnft_trainer/boogu_image/run_boogu_image_pickapic_preference_lora_v1.sh` | 4×GPU |

**Reward models:** OCR-style scoring with `Qwen/Qwen3-VL-8B-Instruct` as a
generative VLM judge; the Edit recipes use PickScore
(`yuvalkirstain/PickScore_v1`).

### FLUX.1-dev

| Property | Detail |
|----------|--------|
| **Checkpoint** | A local FLUX.1-dev diffusers checkpoint (set `MODEL_NAME`) |
| **Architecture** | FLUX double-stream DiT |
| **Modality** | Text → Image (720×720 example recipe) |
| **Pipeline** | Flow-matching with distilled guidance embedding — no negative-prompt CFG branch and no `true_cfg_scale` |
| **Hardware** | Ascend NPU launcher (v0 trainer path, emits the v0 DeprecationWarning; no V1 FLUX recipe yet); full-parameter training |

**Supported trainers:**

| Trainer | Example script | GPU config |
|---------|---------------|------------|
| DanceGRPO (full parameters, HPSv2) | `examples/dancegrpo_trainer/flux1/run_flux1_dev_dancegrpo_fullparam.sh` | 8×NPU |

**Reward model:** HPSv2 (`HPS_v2.1_compressed.pt`, local checkpoint, CPU
reward workers). Prompts are user-supplied text files converted to parquet by
`examples/dancegrpo_trainer/flux1/data_process/prepare_prompts.py`. See
[Examples - FLUX.1-dev DanceGRPO](../examples/flux1/dancegrpo_trainer_flux1.md).

### MiniMax-H3-Image

| Property | Detail |
|----------|--------|
| **Checkpoint** | Local MiniMax-H3-Image release root with `pdd_config.json` and `pdd_fused_heads.safetensors` (`MODEL_PATH`) plus a converted Diffusers-layout transformer (`ACTOR_PATH`) via `checkpoint.py convert` |
| **Architecture** | Audio-free MiniMax H3 DiT with per-step fused PDD output heads |
| **Modality** | Text → Image and Text + Reference Images → Image (`MiniMaxH3ImagePipeline`, up to 12 serialized reference blocks in DiffusionNFT) |
| **Pipeline** | 6-step CFG-distilled PDD sampler (`minimax_h3_image_diffusion_nft`) |
| **Agent loop** | `diffusion_single_turn_agent` (the H3 prompt preparer tokenizes text once for the H3 Qwen3-VL text encoder) |

See [Examples - MiniMax-H3-Image DiffusionNFT](../examples/minimax_h3_image/diffusionnft_trainer_minimax_h3_image.md) for data preparation, checkpoint conversion, and launch instructions.

**Supported trainers:**

| Trainer | Example script | GPU config |
|---------|---------------|------------|
| FlowGRPO (text-to-image LoRA, native Diffusers ≥ 0.43.0) | [H3 Image FlowGRPO recipe](../examples/minimax_h3_image/flowgrpo_trainer_minimax_h3_image.md) | Accelerator validation pending |
| DiffusionNFT (LoRA, dense-text OCR) | `examples/diffusionnft_trainer/minimax_h3_image/run_minimax_h3_image_ocr_lora.sh` | 4×GPU (3 trainer/rollout/VLM-OCR + 1 preference scorer) |

**Reward models:** Weighted sum of PickScore (`yuvalkirstain/PickScore_v1`, 0.5), `Qwen/Qwen3-VL-8B-Instruct` OCR gated by a PP-OCRv6 layout guard (0.2), and HPSv2.1 (`HPS_v2.1_compressed.pt`, 0.3).

---

## Diffusion Video and Audio Models

### Cosmos3 (Edge 4B, Nano 16B & Super 64B)

| Property | Detail |
|----------|--------|
| **Hugging Face ID** | `nvidia/Cosmos3-Edge` (4B), `nvidia/Cosmos3-Nano` (16B), and `nvidia/Cosmos3-Super` / `nvidia/Cosmos3-Super-Text2Image` / `nvidia/Cosmos3-Super-Image2Video` (64B) |
| **Architecture** | Mixture-of-Transformers (`Cosmos3OmniTransformer`, Nemotron/Qwen3 understanding backbone + generation DiT stream with 3D M-RoPE) |
| **Modality** | Text → Image and Text + First-Frame Image → Video (`Cosmos3OmniPipeline` / `Cosmos3OmniDiffusersPipeline`) |
| **Pipeline** | Flow-matching with `[1→0]` shifted schedule, CFG guidance interval gating, and generation-only LoRA (`add_q_proj`, `add_k_proj`, `add_v_proj`, `to_add_out`, plus optional `mlp_moe_gen.{gate_proj,up_proj,down_proj}`) |
| **Condition images** | Zero for T2I; exactly one first-frame reference image for I2V |

**Supported trainers:**

| Trainer | Example script | GPU config |
|---------|---------------|------------|
| FlowGRPO T2I LoRA — Edge 4B (PickScore, V1 sync) | `examples/flowgrpo_trainer/cosmos3/run_cosmos3_edge_t2i_pickscore_lora_v1.sh` | 4×GPU (1×GPU with FSDP offload) |
| FlowGRPO I2V LoRA — Edge 4B (VideoAlign, V1 sync) | `examples/flowgrpo_trainer/cosmos3/run_cosmos3_edge_i2v_videoalign_lora_v1.sh` | 4×GPU (1×GPU with FSDP offload) |
| FlowGRPO T2I LoRA — Nano 16B (`1024×1024` PickScore, V1 sync) | `examples/flowgrpo_trainer/cosmos3/run_cosmos3_nano_t2i_pickscore_lora_v1.sh` | 4×GPU (`FSDP_SIZE=1` on B200; `FSDP_SIZE=4` on 80 GB) |
| FlowGRPO I2V LoRA — Nano 16B (VideoAlign, V1 sync) | `examples/flowgrpo_trainer/cosmos3/run_cosmos3_nano_i2v_videoalign_lora_v1.sh` | 4×GPU (`FSDP_SIZE=1` on B200; `FSDP_SIZE=4` + offload on 80 GB) |
| FlowGRPO T2I LoRA — Super 64B (`1024×1024` PickScore, V1 sync) | `examples/flowgrpo_trainer/cosmos3/run_cosmos3_super_t2i_pickscore_lora_v1.sh` | 4×B200 (`TP=2, FSDP=4`; `TP=4` + offload on 4 or 8× 80 GB) |
| FlowGRPO I2V LoRA — Super 64B (VideoAlign, V1 sync) | `examples/flowgrpo_trainer/cosmos3/run_cosmos3_super_i2v_videoalign_lora_v1.sh` | 4×B200 (`TP=2, FSDP=4`; `TP=4` for 720p / 80 GB offload) |

See [Examples - Cosmos3 FlowGRPO training](../examples/cosmos3/flowgrpo_trainer_cosmos3.md) for data preparation, checkpoint license notes, B200 convergence plots, and H100 parity notes.

### Wan2.2-TI2V-5B

| Property | Detail |
|----------|--------|
| **Hugging Face ID** | `Wan-AI/Wan2.2-TI2V-5B-Diffusers` |
| **Architecture** | Wan-style DiT with separate self-attention and cross-attention |
| **Modality** | Text → Video |
| **Pipeline** | Flow-matching with spatiotemporal latents |
| **Text encoder** | T5 |
| **Latent stream** | Spatiotemporal video latents |
| **Prompt stream** | Text-encoder tokens (cross-attention KV) |
| **SDE variants** | `dance_sde` (recommended, score-based), `sde` (FlowGRPO), `cps` (consistency-preserving) |

**Supported trainers:**

| Trainer | Example script | GPU config |
|---------|---------------|------------|
| DanceGRPO (HPSv3, V1 sync) | `examples/dancegrpo_trainer/wan22/run_wan22_5b_t2v_hpsv3_v1.sh` | 8×GPU |
| DanceGRPO (HPSv3, v0, NPU) | `examples/dancegrpo_trainer/wan22/run_wan22_5b_t2v_hpsv3_auto.sh` | 16×NPU (Ascend 800T A2) |

The CUDA default is the V1 sync recipe (`main_diffusion_v1`, TransferQueue).
The v0 auto-detect launcher is **deprecated** for CUDA and remains for NPU
until a V1 NPU recipe lands.

**Reward model:** HPSv3 (Human Preference Score v3) — local safetensors checkpoint
placed at `$WORKSPACE/CKPT/HPSv3/HPSv3.safetensors`.

The HPSv3 reward is the only validated configuration. Other reward functions
(e.g. OCR, aesthetic score) can be plugged in by changing
`reward.custom_reward_function`.

### LTX-2.3

| Property | Detail |
|----------|--------|
| **Hugging Face ID** | FlowGRPO: `dg845/LTX-2.3-Diffusers`; OmniNFT, DiffusionART: `diffusers/LTX-2.3-Diffusers` |
| **Architecture** | LTX-2 DiT; checkpoint `_class_name` is `LTX2Pipeline` (rollout uses vLLM-Omni `LTX23Pipeline`) |
| **Modality** | Text → Video + Audio; Text + first-frame image → Video + Audio |
| **Pipeline** | Flow-matching with joint audio-video rollouts |
| **Algorithms** | FlowGRPO with CPS transitions; online OmniNFT forward-process training; online DiffusionART on ODE rollouts with per-modality guidance |

For dataset layout and launch overrides, see
[Examples - LTX-2.3 FlowGRPO](../examples/ltx2/flowgrpo_trainer_ltx2.md),
[Examples - LTX-2.3 OmniNFT](../examples/ltx2/omninft_trainer_ltx2.md) and
[Examples - DiffusionART](../examples/diffusionart_trainer.md#ltx-23-text-to-audio-video).

**Supported trainers:**

| Trainer | Example script | GPU config |
|---------|---------------|------------|
| Flow-GRPO (T2AV LoRA) | `examples/flowgrpo_trainer/ltx2/run_ltx2_3_t2av_lora.sh` | 8×GPU (TP=2) |
| Flow-GRPO (TI2VA LoRA) | `examples/flowgrpo_trainer/ltx2/run_ltx2_3_ti2va_lora.sh` | 8×GPU (TP=1) |
| Flow-GRPO (T2AV LoRA, NPU) | `examples/flowgrpo_trainer/ltx2/run_ltx2_3_t2av_lora_npu.sh` | 16×NPU (TP=4) |
| Flow-GRPO (T2AV LoRA, v1 sync) | `examples/flowgrpo_trainer/ltx2/run_ltx2_3_t2av_lora_v1.sh` | 16×NPU (TP=4) or 8×GPU (TP=1) |
| OmniNFT (T2AV LoRA, NPU) | `examples/omninft_trainer/ltx2/run_ltx2_3_omninft_lora_npu.sh` | 16×NPU (TP=4) |
| [DiffusionART](../algo/diffusionart.md) (T2AV LoRA, V1 sync) | `examples/diffusionart_trainer/ltx2/run_ltx2_3_t2av_lora.sh` | 8×GPU (TP=2) |
| [DiffusionOPD](../algo/diffusion_opd.md) (T2AV, single teacher) | `examples/diffusionopd_trainer/ltx2/run_ltx2_3_t2av_opd_npu.sh` | 16×NPU (TP=4, teacher colocated) |

**Reward models:** FlowGRPO uses CLAP (`laion/larger_clap_general`) and
ImageBind (local `.pth`, CC-BY-NC-SA 4.0) for audio-video alignment. OmniNFT
keeps separate VideoAlign, HPSv3, AudioBox Aesthetics, CLAP-unfused, and
Synchformer DeSync components and routes their normalized advantages to the
video and audio loss branches. DiffusionART uses the same five OmniNFT
rewards and routing weights; it turns the routed scores into per-prompt
guidance for the video and the audio latents instead of loss branches. The
DiffusionOPD recipe monitors CLAP and
ImageBind but does not put their scores in the loss — see
[Diffusion On-Policy Distillation](../algo/diffusion_opd.md).

### MiniMax-H3

| Property | Detail |
|----------|--------|
| **Checkpoint** | T2VA uses `FL2VA/` for rollout. The Diffusers actor loads `transformer/` at the repository root, while the VeOmni actor loads `FL2VA/transformer/`. Ref2VA uses `Ref2VA/` and `transformer_ref/` for its dual-DiT actor. |
| **Architecture** | MiniMax H3 transformer (CFG-distilled; no negative prompts) |
| **Modality** | Text → Video + Audio (T2VA); Text + Image → Video + Audio (FL2VA); Text + multiple reference Images → Video + Audio (Ref2VA) |
| **Pipeline** | FlowGRPO and DiffusionNFT with joint video and audio rollouts |
| **Agent loop** | `diffusion_single_turn_agent` (the H3 prompt preparer tokenizes text once for the H3 text encoder) |

See the [FlowGRPO](../examples/minimax_h3/flowgrpo_trainer_minimax_h3.md) and
[DiffusionNFT](../examples/minimax_h3/diffusionnft_trainer_minimax_h3.md) recipes
for checkpoint layout and data preparation. The Ascend T2VA FlowGRPO launchers
default to FSDP2. The synchronous V1 launcher supports VeOmni on Ascend with
`TRAIN_ENGINE=veomni` and actor sequence parallelism fixed at 1.

**Supported trainers:**

| Trainer | Example script | GPU config |
|---------|---------------|------------|
| Flow-GRPO (T2VA LoRA, V1 sync — default) | `examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_v1.sh` | 8×GPU (TP=2) |
| Flow-GRPO (T2VA LoRA, V1 sync, [RL-Kernel zero mismatch](../algo/rl_kernel_zero_mismatch.md)) | `examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_v1_rlkernel.sh` | 8×GPU (TP=4) |
| Flow-GRPO (T2VA LoRA, V1 sync, VeOmni) | `examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_v1_npu.sh` | [6×A5 example (TP=2)](install_npu.md#minimax-h3-veomni-on-a5) |
| Flow-GRPO (FL2VA LoRA, V1 sync — default) | `examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_fl2va_lora_v1.sh` | 8×GPU (TP=4) |
| Flow-GRPO (Ref2VA LoRA, V1 sync) | `examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_ref2va_lora_v1.sh` | 8×GPU (TP=2) |
| Flow-GRPO (Ref2VA LoRA, V1 sync, NPU) | `examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_ref2va_lora_v1_npu.sh` | 16×NPU (TP=4) |
| Flow-GRPO (T2VA LoRA, V1 sync, Cambricon MLU) | `examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_v1_mlu.sh` | 8×MLU (TP=2) |
| DiffusionNFT (T2VA LoRA) | `examples/diffusionnft_trainer/minimax_h3/run_minimax_h3_t2va_lora.sh` | 8×GPU (TP=2) |
| DiffusionNFT (T2VA LoRA, Ascend NPU) | `examples/diffusionnft_trainer/minimax_h3/run_minimax_h3_t2va_lora_npu.sh` | 16×NPU (FSDP=8, TP=4, CPU offload) |
| DiffusionNFT (FL2VA LoRA) | `examples/diffusionnft_trainer/minimax_h3/run_minimax_h3_fl2va_lora.sh` | 8×GPU (TP=4) |
| DiffusionNFT (Ref2VA LoRA) | `examples/diffusionnft_trainer/minimax_h3/run_minimax_h3_ref2va_lora.sh` | 8×GPU (TP=4) |

**Reward models:** CLAP and ImageBind (audio-video alignment), same pair as LTX-2.3.

---

## Unified Multimodal Models

### BAGEL

| Property | Detail |
|----------|--------|
| **Architecture** | Unified multimodal understanding + generation |
| **Modality** | Text + Image (understand and generate) |
| **Deploy config** | `examples/flowgrpo_trainer/bagel/bagel_deploy_config.yaml` |
| **Rollout** | vLLM-Omni with per-stage YAML for engine memory/batching control |

**Supported trainers:**

| Trainer | Example script | GPU config |
|---------|---------------|------------|
| Flow-GRPO (LoRA, OCR) | `examples/flowgrpo_trainer/bagel/run_bagel_ocr_lora.sh` | 4×GPU |
| Flow-GRPO (LoRA, PickScore) | `examples/flowgrpo_trainer/bagel/run_bagel_pickscore_lora.sh` | 4×GPU |

BAGEL uses a per-stage deploy YAML that overrides top-level vLLM engine arguments
— tune `gpu_memory_utilization` and batch sizes directly in the stage config file.

**NPU is not supported yet:** on vLLM-Omni ≥ 0.24, BAGEL LoRA requires merged
weight sync (`actor_rollout_ref.model.lora.merge=true`) — adapter sync silently
binds zero modules on the fused MoT layout and reward stays flat — and merged
sync is not validated on NPU. An NPU launcher exists in `examples/` but is not
a supported recipe until that validation lands.

---

## Omni-Modality Models

### Fish Realtime1-Mini-Thinker

| Property | Detail |
|----------|--------|
| **Hugging Face ID** | `fishaudio/realtime1-mini-thinker` |
| **Modality** | Audio and text input, text output |
| **Training** | Full-parameter GRPO with FSDP2, including the audio encoder and projections |
| **Rollout** | Single-stage vLLM-Omni with tensor parallelism |
| **Recipe** | [AudioMCQ GRPO](../examples/fish_realtime1/grpo_trainer_fish_realtime1.md), [Temporal LALM GRPO](../examples/fish_realtime1/grpo_trainer_fish_realtime1.md#temporal-audio-reasoning) |

### Qwen3-Omni-30B-A3B Thinker

| Property | Detail |
|----------|--------|
| **Hugging Face ID** | `Qwen/Qwen3-Omni-30B-A3B-Instruct` |
| **Architecture** | Omni-modality Thinker with Mixture-of-Experts (30B total, 3B active) |
| **Modality** | Text + Image + Audio + Video (understand and generate) |
| **Trainer type** | GSPO (V1 sync via `verl_omni.trainer.main_omni`) and offline DPO (`algorithm.sample_source=offline`) |
| **FSDP** | FSDP2 with LoRA (rank 32 for V1), param and optimizer CPU offload |
| **Rollout** | vLLM-Omni TP=2 colocated on the same GPUs as the FSDP actor |
| **Stage config** | Auto-generated deploy config via `+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.pipeline_name="qwen3_omni_moe"` |
| **True on-policy** | Optional bitwise-equal rollout and actor log-probs for text-only, full-parameter GSPO runs on Hopper GPUs with rollout TP=1, not the LoRA and TP=2 setup of the rows above; full scope in [True On-Policy](../algo/true_on_policy.md) |

For version requirements and detailed setup instructions, see
[Examples - Qwen3-Omni Thinker GSPO Trainer](../examples/gspo_trainer.md).

**Supported trainers:**

| Trainer | Example script | GPU config |
|---------|---------------|------------|
| GSPO (text) | `examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_v1.sh` | 4×H100/H200 80GB |
| GSPO (full, VeOmni; text/image) | `examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_veomni.sh` | 2×8 GPU (recipe default) |
| GSPO (image) | `examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_mmk12_v1.sh` | 4×H100/H200 80GB |
| GSPO (AVQA, NPU) | `examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_avqa_v1.sh` | 16×NPU (Atlas 800T A3) |
| Offline DPO (LoRA) | `examples/dpo_trainer/qwen3_omni/run_qwen3_omni_omni_preference_lora.sh` | 4×H800 |
| [GSPO OPD (image, NPU)](../algo/omni_opd.md) | `examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_mmk12_v1_opd_npu.sh` | 32×NPU (2 x Atlas 800T A3) |
| GSPO (AudioMCQ, Megatron, separate-async) | `examples/gspo_trainer/qwen3_omni/run_qwen3_omni_megatron_audiomcq_separate_async.sh` | 32×A100 80GB (4 train + 4 rollout GPUs/node). Experimental; not reproducible from the current public pins. See the [AudioMCQ recipe](../examples/qwen3_omni/gspo_trainer_qwen3_omni.md). |
| GSPO (AVQA image+audio, Megatron, separate-async) | `examples/gspo_trainer/qwen3_omni/run_qwen3_omni_megatron_avqa_separate_async.sh` | 8 GPUs by default (4 actor + 4 rollout); optional 6-GPU layout. Validated on H200 with development dependencies; experimental, public-pin reproducibility remains unverified. See the [AVQA recipe](../examples/qwen3_omni/gspo_trainer_qwen3_omni.md). |

The default GSPO actor (FSDP2, 30B + LoRA r=32 with offloading) and vLLM-Omni rollout (TP=2)
colocate on the same 4 GPUs. Megatron full-parameter is a separate-async variant, not a replacement for FSDP2 LoRA. The rollout deploy config is auto-generated from
`pipeline_name=qwen3_omni_moe` — tune rollout memory/batching through standard
verl CLI overrides (e.g. `actor_rollout_ref.rollout.gpu_memory_utilization=0.4`)
rather than a separate per-stage YAML file. Offline DPO reads Omni-Preference
parquet pairs and does not start rollout or reward workers.

---

### Qwen3-TTS-12Hz-0.6B Base

| Property | Detail |
|----------|--------|
| **Hugging Face ID** | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` |
| **Trainable component** | Talker codec-0 policy; full-parameter and Hindi SFT-LoRA examples |
| **Rollout** | Two-stage vLLM-Omni Talker + code2wav pipeline |
| **Algorithm** | Stock GRPO, vanilla PPO loss, optional direct KL |
| **Reward** | Generic decoded-audio reward; SpeechJudge-BTRM and Whisper CER external scorers |

Both examples use two training GPUs and an independently deployed audio scorer.
The Hindi recipe starts from the public Hindi SFT adapter merged into the Base,
then trains a fresh rank-8 GRPO LoRA on IndicVoices-R prompts.
See [Qwen3-TTS GRPO with an audio reward](../examples/qwen3_tts/grpo_trainer_qwen3_tts.md).

**Supported trainers:**

| Trainer | Example script | GPU config |
|---------|---------------|------------|
| GRPO (full parameters) | `examples/grpo_trainer/qwen3_tts/run_qwen3_tts_grpo.sh` | 2×GPU |
| GRPO (Hindi SFT-LoRA) | `examples/grpo_trainer/qwen3_tts/run_qwen3_tts_hindi_grpo.sh` | 2×GPU |

---

### MiniCPM-o 4.5

| Property | Detail |
|----------|--------|
| **Hugging Face ID** | `openbmb/MiniCPM-o-4_5` (`trust_remote_code` required) |
| **Architecture** | Omni-modality autoregressive Thinker |
| **Modality** | Text + Image + Audio + Video → Text |
| **Trainer type** | GSPO with LoRA (omni V1 trainer) and offline DPO (`algorithm.sample_source=offline`); on-policy distillation via a frozen `vllm_omni` teacher pool |
| **Rollout** | vLLM-Omni colocated with the actor, same layout as the Qwen3-Omni Thinker recipes |

Hyperparameters are copied verbatim from the proven Qwen3-Omni AVQA recipe;
only the model-specific lines differ. See
[Examples - MiniCPM DPO](../examples/minicpm/dpo_trainer_minicpm.md) and
[Examples - MiniCPM-o OPD](../examples/minicpm_o/opd_trainer_minicpm_o.md).

**Supported trainers:**

| Trainer | Example script | GPU config |
|---------|---------------|------------|
| GSPO (AVQA LoRA, V1) | `examples/gspo_trainer/minicpm/run_minicpmo_4_5_thinker_gspo_lora_avqa_v1.sh` | 4×GPU |
| GSPO (AVQA LoRA, V1, separate-async) | `examples/gspo_trainer/minicpm/run_minicpmo_4_5_thinker_gspo_lora_avqa_separate_async_v1.sh` | 4×GPU |
| Offline DPO (LoRA, Omni-Preference) | `examples/dpo_trainer/minicpm/run_minicpm_omni_preference_lora.sh` | 4×GPU |
| [Simplex OPD](../algo/omni_opd.md) (GSPO + teacher pool) | `examples/opd_trainer/minicpm_o/run_simplex_opd_lora.sh` | 8×GPU (4 student + 4 teacher) |

**Reward models:** AVQA recipe reward; `DATASET` selects the OPD task and
reward (`avqa`, `mmk12` rule-based, or `gsm8k` via `data_source="openai/gsm8k"`).

---

## Model Architecture Summary

| Model | Architecture | Text encoder |
|-------|-------------|-------------|
| Qwen-Image | MM-DiT | Qwen2 + T5 |
| Qwen-Image-Edit | MM-DiT (I2I concat) | Qwen2.5-VL |
| SD3.5 Medium | MM-DiT | CLIP-L + CLIP-G + T5 |
| Boogu-Image | Double/single-stream DiT | Qwen3-VL |
| Cosmos3 (Edge 4B / Nano 16B / Super 64B) | Mixture-of-Transformers (DiT + Nemotron/Qwen3) | Nemotron / Qwen3-VL |
| Wan2.2-TI2V-5B | Wan DiT | T5 |
| LTX-2.3 | LTX-2 DiT | LTX text encoder |
| MiniMax-H3 | MiniMax H3 transformer | H3 text encoder |
| MiniMax-H3-Image | Audio-free MiniMax H3 DiT (6-step PDD) | Qwen3-VL |
| BAGEL | Unified MM | — |
| Qwen3-Omni-30B | Omni MoE | Qwen3 |
| Fish Realtime1-Mini-Thinker | Audio-conditioned MoE (Thinker) | Qwen3.5 MoE |
| MiniCPM-o 4.5 | Omni-modality AR (Thinker) | MiniCPM-o |
| Qwen3-TTS-12Hz-0.6B | Talker + code2wav | Qwen3 |

---

## Reward Models

| Reward model | HF ID / Source | Modality | Used by | Deployment |
|-------------|---------------|----------|---------|------------|
| Qwen3-VL-8B-Instruct | `Qwen/Qwen3-VL-8B-Instruct` | Vision-Language | Qwen-Image (all trainers) | vLLM, TP=4, colocated |
| Qwen2.5-VL-3B-Instruct | `Qwen/Qwen2.5-VL-3B-Instruct` | Vision-Language | SD3.5 (Flow-GRPO, DGPO, DiffusionOPD) | vLLM, TP=1, dedicated pool |
| PickScore | `yuvalkirstain/PickScore_v1` | Vision (preference) | Qwen-Image-Edit (Flow-GRPO), BAGEL (PickScore recipe), Cosmos3 Edge/Nano/Super (T2I Flow-GRPO), SD3.5 (MOPD monitor) | Local CLIP load, async workers |
| HPSv3 | Local `.safetensors` | Vision (aesthetic) | Wan2.2 (DanceGRPO) | Local safetensors load |
| VideoAlign | OmniNFT VideoReward checkpoint + Qwen2-VL-2B | Video + Text | LTX-2.3 (OmniNFT, DiffusionART), Cosmos3 Edge/Nano/Super (I2V Flow-GRPO) | Native named-model workers |
| HPSv3 (OmniNFT definition) | Local `.safetensors` + Qwen2-VL-7B | Video + Text | LTX-2.3 (OmniNFT, DiffusionART) | Native named-model workers |
| AudioBox Aesthetics | Local `audiobox-aesthetics` checkpoint | Audio + Text | LTX-2.3 (OmniNFT, DiffusionART) | Native named-model workers |
| CLAP (OmniNFT definition) | Local HTSAT-unfused checkpoint | Audio + Text | LTX-2.3 (OmniNFT, DiffusionART) | Native named-model workers |
| Synchformer DeSync | OmniNFT Synchformer checkpoint | Audio + Video | LTX-2.3 (OmniNFT, DiffusionART) | Native named-model workers |
| CLAP | `laion/larger_clap_general` | Audio | LTX-2.3 (Flow-GRPO), MiniMax-H3 (Flow-GRPO, DiffusionNFT) | Local transformers load |
| ImageBind | Local `.pth` | Audio + Video | LTX-2.3 (Flow-GRPO), MiniMax-H3 (Flow-GRPO, DiffusionNFT) | Local ImageBind package (CC-BY-NC-SA 4.0) |
| DiNa-LRM | HTTP latent scorer | Diffusion latents | SD3.5 (Flow-GRPO DRM) | Separate `diffusion-rm` process, safetensors HTTP |
| HTTP scorer | External HTTP service | Image/audio | Any model | Pickle image or JSON audio protocol |
| SpeechJudge-BTRM | `RMSnow/SpeechJudge-BTRM` | Audio quality | Qwen3-TTS example | External service; CC-BY-NC-4.0 |
| Whisper large-v3-turbo | `openai/whisper-large-v3-turbo` | Audio (ASR CER) | Qwen3-TTS Hindi GRPO | External JSON audio scorer |
| JPEG incompressibility | Rule-based | Image stats | Any diffusion model | No model process needed |
| SQUIM objective | torchaudio bundle (28 MB); weights CC-BY 4.0 | Audio (no-reference quality: STOI, PESQ, SI-SDR) | Qwen3-TTS GRPO via `MultiAudioRewardManager` (`solution_audio=(waveform, sample_rate)`) | In-process load; requires the `omni` extra (torchaudio); cache via `TORCH_HOME` |

For end-to-end instructions on setting up each reward, see the respective
trainer's README in `examples/`.

---

## Which Trainer for Which Model?

| Algorithm | Qwen-Image | Qwen-Image-Edit | SD3.5 | Boogu-Image | FLUX.1-dev | Cosmos3 | Wan2.2 | LTX-2.3 | MiniMax-H3 | MiniMax-H3-Image | BAGEL | Qwen3-Omni | MiniCPM-o 4.5 | Qwen3-TTS | Fish Realtime1-Mini-Thinker |
|-----------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| GRPO | — | — | — | — | — | — | — | — | — | — | — | — | — | GPU ✅ | GPU ✅ |
| Flow-GRPO | NPU ✅<br>GPU ✅ | NPU ✅<br>GPU ✅ | GPU ✅ | GPU ✅ | — | GPU ✅ | — | NPU ✅<br>GPU ✅ | NPU ✅<br>GPU ✅<br>MLU ✅ | — | GPU ✅ | — | — | — | — |
| Flow-DPPO | GPU ✅ | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| GRPO-Guard | NPU ✅<br>GPU ✅ | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| Mix-GRPO | NPU ✅<br>GPU ✅ | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| DanceGRPO | — | — | — | — | NPU ✅ | — | NPU ✅<br>GPU ✅ | — | — | — | — | — | — | — | — |
| DPO | NPU ✅<br>GPU ✅ | — | GPU ✅ | — | — | — | — | — | — | — | — | GPU ✅ | GPU ✅ | — | — |
| DiffusionNFT | NPU ✅<br>GPU ✅ | — | — | GPU ✅ | — | — | — | — | NPU ✅ (T2VA)<br>GPU ✅ | GPU ✅ | — | — | — | — | — |
| OmniNFT | — | — | — | — | — | — | — | ✅ | — | — | — | — | — | — | — |
| [CRD](../algo/crd.md) | — | — | GPU ✅ (Medium LoRA, FSDP2) | — | — | — | — | — | — | — | — | — | — | — | — |
| [DGPO](../algo/dgpo.md) | — | — | GPU ✅ | — | — | — | — | — | — | — | — | — | — | — | — |
| [DiffusionART](../algo/diffusionart.md) | GPU smoke e2e | — | — | — | — | — | — | WIP | — | — | — | — | — | — | — |
| [DualGRPO](../algo/dualgrpo.md) | GPU smoke e2e | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| [AWM](../algo/awm.md) | — | — | GPU ✅ | — | — | — | — | — | — | — | — | — | — | — | — |
| [DiffusionOPD](../algo/diffusion_opd.md) (incl. MOPD) | — | — | GPU ✅ | — | — | — | — | NPU ✅ | — | — | — | — | — | — | — |
| [DanceOPD](../algo/danceopd.md) | — | — | GPU ✅ | — | — | — | — | — | — | — | — | — | — | — | — |
| GSPO (incl. OPD) | — | — | — | — | — | — | — | — | — | — | — | NPU ✅<br>GPU ✅ | GPU ✅ | — | — |

HunyuanImage-3.0 (MixGRPO / SRPO) appears on the project README as Planned or
WIP and does not yet have a ready-to-run recipe, so it is omitted from the
catalogue above. Qwen3-TTS DPO and GSPO remain WIP; its ready-to-run GRPO recipe
is listed above.
