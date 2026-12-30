# MAGI-2 482B MoE Offline Unprojected DMD2 Distillation

Last updated: 12/30/2026

This recipe distills the released 16-step `sand-ai/MAGI-2` (482B MoE, joint video + audio
single-stream DiT) down to a **4-step** student using **offline actor-only Unprojected DMD2**
on 8× or 16× B300 (288 GB HBM) GPUs.

## Key Design Points

- **Actor-only offline V1 loop (`algorithm.sample_source=offline`)**: no vLLM-Omni rollout
  server runs during training; all GPUs belong to the FSDP2 actor pool.
- **Zero-duplication 482B loading**: uses `Magi2ForTraining` + `FSDP2LoadPlan` to stream
  the indexed BF16/FP32 safetensors base checkpoint directly into per-rank FSDP2 shards on
  meta-allocated parameters (no rank-0 full-model copy).
- **Three LoRA adapters (`default`, `fake`, `ema`) in FP32**:
  - `default`: 4-step student LoRA updated with dual-modality `DMDLoss` (`video_weight`,
    `audio_weight`, independent per-modality DMD normalizers).
  - `fake`: critic LoRA trained for `dmd.fake_update_ratio` denoising steps per student step
    with an auxiliary AdamW optimizer (`dmd.fake_score_optim`).
  - `ema`: exponential moving average of `default` exported for inference (`export_role=student_ema`).
  - Frozen base checkpoint (`disable_adapter()`) acts directly as the 16-step teacher.
- **Exact dual-shift clocks & teacher-grid support**:
  - Video shift `7.0` and audio shift `3.0` (`dmd.video_timestep_shift=7.0`,
    `dmd.audio_timestep_shift=3.0`).
  - `dmd.score_timestep_mode=teacher_grid` samples score timesteps strictly on the 16-step
    teacher's interior grid `{1..15}` so the distilled teacher is never queried out of support.
- **Lightweight checkpoints & CPU-only vLLM-Omni export**:
  - `actor_rollout_ref.actor.checkpoint.save_lora_only=true` saves only LoRA weights and
    optimizer states.
  - `export_vllm_lora.py` merges FSDP2 LoRA shards on CPU and rewrites keys to vLLM-Omni's
    `base_model.model.transformer.*` layout.

## Step 1: Prepare Combo 1 Prompt Pool

Combo 1 merges deduplicated T2AV prompt corpora with zero train/val leakage (SHA-256 text
deduplication reserves validation prompts first):

- **Train (40k default)**: `zjwfufu/SMD-H3-T2VA-100K` (28k) + `JavisVerse/TAVGBench_clean`
  (12k) + optional `wxli318/Omni-R2V` (`--omni-r2v-count`).
- **Validation (96 default, evenly covering `540p 4s/6s` and `720p 8s/10s`)**:
  `NJU-LINK/T2AV-Compass` (48) + `JavisVerse/JavisBench` (48) + optional `dorni/Verse-Bench`.

```bash
python3 examples/dmd_trainer/magi2/prepare_combo1_prompts.py \
    --output-dir "$WORKSPACE/data/magi2_dmd2/prompts" \
    --seed 42
```

For air-gapped clusters, map local `.jsonl`/`.json`/`.parquet` files with repeatable
`--source-override NAME=PATH` flags (source names: `smd_h3_t2va`, `tavgbench_clean`,
`omni_r2v`, `t2av_compass`, `javisbench`, `verse_bench`).

## Step 2: Build the Offline Qwen3.5-27B Prompt-Embedding Cache

Pre-encode the prompts once on GPU with `verl_omni.utils.dataset.magi2_prompt_cache` so
training never loads the Qwen3.5-27B text encoder:

```bash
python3 examples/dmd_trainer/magi2/build_prompt_cache.py \
    --prompts-jsonl "$WORKSPACE/data/magi2_dmd2/prompts/train_prompts.jsonl" \
    --output-dir "$WORKSPACE/data/magi2_dmd2/prompt_cache_train" \
    --model-dir "$MODEL_PATH/text_encoder" \
    --device cuda \
    --dtype bfloat16
```

Pass `--negative-prompt "..."` only if you plan to train with `dmd.teacher_guidance_scale > 1.0`
(the released 16-step `sand-ai/MAGI-2` checkpoint defaults to `teacher_guidance_scale=1.0`).

## Step 3: Launch Offline DMD2 Distillation

### Phase 1: 8× B300 (540p 4s–6s, single node)

```bash
MODEL_PATH=/path/to/MAGI-2 \
PROMPT_CACHE_DIR="$WORKSPACE/data/magi2_dmd2/prompt_cache_train" \
OUTPUT_DIR="$WORKSPACE/checkpoints/magi2_dmd2_540p_8xb300" \
bash examples/dmd_trainer/magi2/run_magi2_dmd2_8xb300.sh
```

### Phase 2: 16× B300 (720p 8s–10s or larger global batch, 2 nodes × 8 GPUs)

Start a 2-node Ray cluster first, then run on the head node:

```bash
MODEL_PATH=/path/to/MAGI-2 \
PROMPT_CACHE_DIR="$WORKSPACE/data/magi2_dmd2/prompt_cache_train" \
OUTPUT_DIR="$WORKSPACE/checkpoints/magi2_dmd2_720p_16xb300" \
bash examples/dmd_trainer/magi2/run_magi2_dmd2_16xb300.sh
```

## Step 4: Export EMA LoRA on CPU and Evaluate with vLLM-Omni

Export any saved checkpoint without GPUs or instantiating the 482B model:

```bash
python3 examples/dmd_trainer/magi2/export_vllm_lora.py \
    --input-dir "$OUTPUT_DIR/global_step_2000/actor" \
    --output-dir "$OUTPUT_DIR/global_step_2000/vllm_ema_lora" \
    --adapter-name ema \
    --dtype bfloat16 \
    --verify
```

Then run offline 4-step vs 16-step teacher comparisons on
`$WORKSPACE/data/magi2_dmd2/prompts/val_prompts.jsonl` using vLLM-Omni MAGI-2 with the
exported `vllm_ema_lora` adapter directory.
