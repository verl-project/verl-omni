# Qwen-Image 2.1 DiffusionNFT

Last updated: 12/23/2026

Train DiT LoRA adapters or the full DiT for text-to-image OCR or editing with one to four ordered reference images.
The Qwen3-VL encoder, VAE, and reward model stay frozen in both modes.

## Model setup

Use a checkpoint with `processor`, `text_encoder`, `transformer`, `vae`, and `scheduler` directories.
If `processor/config.json` is missing, the launcher needs write access to copy it from `text_encoder/config.json`.
See [GPU dependencies](../../../pyproject.toml) for the current package versions.

The 200-step LoRA OCR experiment used PyTorch 2.13.0+cu130, vLLM 0.30.0, Transformers 5.14.1, and a vLLM-Omni
wheel built from `f35e1b592eeb5377b14dc5764e39089aa5321df6` with Diffusers pinned to 0.41.0.
The LoRA editing experiment used PyTorch 2.14.0+cu130, vLLM 0.33.0, Transformers 5.19.0, Diffusers 0.43.0,
PEFT 0.22.0, and vLLM-Omni `6039984e3`.

Use these checkpoint revisions to match the experiments. Set the local paths below to the downloaded directories.

| Component | Repository | Revision |
| --- | --- | --- |
| Generator | `Qwen/Qwen-Image-2.1` | `d26bb61231c349cf6b7896fa83353113880e1ba3` |
| OCR judge | `Qwen/Qwen3-VL-8B-Instruct` | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` |
| Editing reward | `yuvalkirstain/PickScore_v1` | `a4e4367c6dfa7288a00c550414478f865b875800` |
| PickScore processor | `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` | `1c2b8495b28150b8a4922ee1c8edee224c284c0c` |

## Prepare data

Run the setup and the chosen task in the same shell from the repository root.

```bash
recipe=examples/diffusionnft_trainer/qwen_image_21
export QWEN21_MODEL_PATH=/models/Qwen-Image-2.1
```

### Text-to-image OCR

Place the original [Flow-GRPO OCR](https://github.com/yifan123/flow_grpo/tree/879042cf5707f8b90daa98d147d7deac2317c5da/dataset/ocr)
`train.txt` and `test.txt` in `/data/ocr-raw`. Convert them with the shared Qwen-Image script.

```bash
mkdir -p /data/ocr
python examples/flowgrpo_trainer/data_process/qwenimage_ocr.py \
    --input_dir /data/ocr-raw --output_dir /data/ocr
```

If you already have the Parquet files, start here. Each row needs a `prompt` with one text user message
and a text answer in `reward_model.ground_truth`. The converter keeps an existing `data_source` or uses
`ocr` by default. It keeps a text user message in `negative_prompt` or supplies a blank one. For Flow-GRPO
OCR files, it removes the legacy system message from both prompts. The converter drops cached prompt token IDs
so Qwen-Image 2.1 tokenizes the converted text. It preserves reward labels and sample metadata.

```bash
python "$recipe/prepare_ocr_data.py" --train /data/ocr/train.parquet \
    --val /data/ocr/test.parquet --output-dir /data/qwen21-ocr
```

### Image editing

For editing, place `train.jsonl`, `test.jsonl`, and the images under one directory. Each record needs a text
`prompt` and one to four ordered `media` entries. Set `modality` to `image`, `role` to `condition`, and
`uri` to a relative image path. The converter preserves `metadata.global_id` when supplied and uses the
split and row number otherwise. It stores the original reference images for generation.
PickScore compares the generated image with the editing instruction. It scores RGBA images on a white
background. Set `PICKSCORE_MODEL_PATH` to use a local checkpoint. The default is `yuvalkirstain/PickScore_v1`.

The [UniRL editing split](https://github.com/Tencent-Hunyuan/UniRL/tree/d38b677ad642d3c7c86b1625850d86a6c406f6f1/datasets/image_edit)
uses this format. For custom data, omit `--data-source` to use the default label `image_edit`, or set your own label.

```bash
python "$recipe/prepare_edit_data.py" --input-dir /data/unirl --output-dir /data/qwen21-edit \
    --data-source unirl/image_edit
```

## Training

All four launchers use the V1 synchronous trainer with four GPUs, FSDP2, CPU offload, 512 × 512 images,
40 sampling steps, and 20 updates by default. Set `QWEN21_RESOLUTION` or `QWEN21_UPDATES` to change these defaults.
Append Hydra overrides to the command or use `--cfg job` to inspect the configuration before training.
The shared diffusion loop uses the Qwen-Image 2.1 prompt hook. vLLM-Omni prepares reference images and encodes prompts.

### Full DiT training

With `lora_rank=0`, FSDP2 updates FP32 weights at `1e-5` and computes in BF16. Rollout uses the old policy,
refreshed every two steps. The reference policy stays frozen. Each step uses four prompts, two images per
prompt, and four of 40 timesteps per image (`algorithm.timestep_fraction=0.1`). Set the fraction to `1.0`
to train on every timestep. OCR samples 7,200 records with seed 42. Edit uses the full training split.

We tested both tasks on four A800 80 GB GPUs. Keep `offload_policy=true` and set `fsdp_size` to the GPU count
on one node. For mixed reference lengths, use an Edit micro-batch of one. The trainer saves and evaluates
every five steps by default. The three-step examples skip both.

**Text-to-image OCR**

```bash
export QWEN21_TRAIN_DATA=/data/qwen21-ocr/train.parquet
export QWEN21_VAL_DATA=/data/qwen21-ocr/val.parquet
export QWEN21_REWARD_MODEL_PATH=/models/Qwen3-VL-8B-Instruct
export QWEN21_OUTPUT_DIR=/checkpoints/qwen21-ocr-full
QWEN21_UPDATES=3 bash "$recipe/run_qwen_image_21_ocr_full_v1.sh" \
    trainer.resume_mode=disable trainer.save_freq=-1 trainer.test_freq=-1
```

**Save and restore OCR**

Reuse the OCR paths above in the same shell. Save steps 3 and 4, then restore step 3 in a separate directory
and repeat step 4, including the old-policy refresh. Allow space for three checkpoints (about 106 GiB each
on four GPUs). For remote storage, copy the entire step directory, including `actor/old_policy` and `data.pt`,
back to local storage before restoring. Use the same base model to rebuild the reference policy.

```bash
export QWEN21_OUTPUT_DIR=/checkpoints/qwen21-ocr-full-save
QWEN21_UPDATES=4 bash "$recipe/run_qwen_image_21_ocr_full_v1.sh" \
    trainer.resume_mode=disable trainer.save_freq=3 trainer.test_freq=-1

checkpoint="$QWEN21_OUTPUT_DIR/global_step_3"
export QWEN21_OUTPUT_DIR=/checkpoints/qwen21-ocr-full-restore
QWEN21_UPDATES=4 bash "$recipe/run_qwen_image_21_ocr_full_v1.sh" \
    trainer.resume_mode=resume_path "trainer.resume_from_path=$checkpoint" trainer.save_freq=3 trainer.test_freq=-1
```

**Image editing with PickScore**

```bash
export QWEN21_TRAIN_DATA=/data/qwen21-edit/train.parquet
export QWEN21_VAL_DATA=/data/qwen21-edit/test.parquet
export QWEN21_OUTPUT_DIR=/checkpoints/qwen21-edit-full
export PICKSCORE_MODEL_PATH=/models/PickScore_v1
processor=/models/CLIP-ViT-H-14-laion2B-s32B-b79K

QWEN21_UPDATES=3 bash "$recipe/run_qwen_image_21_edit_full_v1.sh" \
    "+reward.models.pickscore.executor.kwargs.processor_path=$processor" \
    trainer.resume_mode=disable trainer.save_freq=-1 trainer.test_freq=-1
```

### LoRA training

LoRA uses rank 64 and alpha 128 on the query, key, value, and output projections.
For the four-GPU defaults, set the task paths from the corresponding section below and run
`bash "$recipe/run_qwen_image_21_ocr_lora_v1.sh"` or `bash "$recipe/run_qwen_image_21_edit_lora_v1.sh"`.

## Reproduce the 200-step experiments

Each LoRA run used one node with eight A800 80 GB GPUs, 512 × 512 images, and seed 42. Both runs used all
10 training timesteps and 40 denoising steps for validation. Choose a fresh output directory for each run.

### Text-to-image OCR

The loader selects 7,200 of 19,653 training records with seed 42. Each trainer step generates 16 candidates
for each of 24 prompts. Validation runs on 1,018 records every 20 steps. The experiment used a 4,096-token
OCR judge budget. The launcher defaults to 256 tokens.

```bash
export QWEN21_TRAIN_DATA=/data/qwen21-ocr/train.parquet
export QWEN21_VAL_DATA=/data/qwen21-ocr/val.parquet
export QWEN21_OUTPUT_DIR=/checkpoints/qwen21-ocr
export QWEN21_REWARD_MODEL_PATH=/models/Qwen3-VL-8B-Instruct

QWEN21_UPDATES=200 QWEN21_SEED=42 QWEN21_RESOLUTION=512 \
    bash "$recipe/run_qwen_image_21_ocr_lora_v1.sh" \
    data.train_max_samples=7200 data.seed=42 data.train_batch_size=24 \
    data.val_max_samples=-1 data.val_batch_size=32 data.validation_shuffle=false \
    data.shuffle=true data.filter_overlong_prompts=false data.truncation=error \
    actor_rollout_ref.actor.optim.lr=3e-4 \
    actor_rollout_ref.actor.diffusion_loss.clip_ratio=1e-5 \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=8 \
    actor_rollout_ref.actor.fsdp_config.offload_policy=false \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.actor.ppo_mini_batch_size=12 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=24 \
    actor_rollout_ref.rollout.n=16 actor_rollout_ref.rollout.agent.num_workers=8 \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=10 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=40 \
    +actor_rollout_ref.rollout.val_kwargs.seed=42 \
    reward.num_workers=2 reward.models.ocr.rollout.response_length=4096 \
    trainer.n_gpus_per_node=8 trainer.resume_mode=disable trainer.val_before_train=false \
    trainer.save_freq=60 trainer.test_freq=20
```

### Single-reference editing with PickScore

Use all 19,000 UniRL training records and all 1,000 test records. Each trainer step generates eight
candidates for each of eight prompts. Evaluate before the first update and every 50 steps.

```bash
export QWEN21_TRAIN_DATA=/data/qwen21-edit/train.parquet
export QWEN21_VAL_DATA=/data/qwen21-edit/test.parquet
export QWEN21_OUTPUT_DIR=/checkpoints/qwen21-edit
export PICKSCORE_MODEL_PATH=/models/PickScore_v1
processor=/models/CLIP-ViT-H-14-laion2B-s32B-b79K

QWEN21_UPDATES=200 QWEN21_SEED=42 QWEN21_RESOLUTION=512 \
    bash "$recipe/run_qwen_image_21_edit_lora_v1.sh" \
    data.train_max_samples=-1 data.seed=42 data.train_batch_size=8 \
    data.val_max_samples=-1 data.val_batch_size=32 data.validation_shuffle=false \
    data.shuffle=true data.filter_overlong_prompts=false data.truncation=error \
    actor_rollout_ref.actor.optim.lr=3e-4 \
    actor_rollout_ref.actor.diffusion_loss.clip_ratio=1e-5 \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=8 \
    actor_rollout_ref.actor.fsdp_config.offload_policy=false \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.agent.num_workers=8 \
    actor_rollout_ref.rollout.max_prompt_embed_length=4096 \
    actor_rollout_ref.rollout.pipeline.max_sequence_length=4096 \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=10 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=40 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.max_sequence_length=4096 \
    +actor_rollout_ref.rollout.val_kwargs.seed=42 \
    reward.num_workers=2 "+reward.models.pickscore.executor.kwargs.processor_path=$processor" \
    trainer.n_gpus_per_node=8 trainer.resume_mode=disable trainer.val_before_train=true \
    trainer.save_freq=50 trainer.test_freq=50
```
