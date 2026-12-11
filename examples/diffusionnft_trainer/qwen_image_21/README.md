# Qwen-Image 2.1 DiffusionNFT LoRA

Last updated: 12/11/2026

Train LoRA adapters for text-to-image OCR or image editing with one to four ordered reference images.
Only the DiT adapters receive updates. The base DiT, Qwen3-VL encoder, VAE, and reward model stay frozen.

## Model setup

Use a checkpoint with `processor`, `text_encoder`, `transformer`, `vae`, and `scheduler` directories.
If `processor/config.json` is missing, the launcher needs write access to copy it from `text_encoder/config.json`.
See [GPU dependencies](../../../pyproject.toml) for the current package versions.

The 200-step OCR experiment used PyTorch 2.13.0+cu130, vLLM 0.30.0, Transformers 5.14.1, and a vLLM-Omni
wheel built from `f35e1b592eeb5377b14dc5764e39089aa5321df6` with Diffusers pinned to 0.41.0.

## Prepare data

Run the commands from the repository root. Set the generation model path for both tasks:

```bash
recipe=examples/diffusionnft_trainer/qwen_image_21
export QWEN21_MODEL_PATH=/models/Qwen-Image-2.1
```

For OCR, pass training and validation Parquet files. Each row needs a `prompt` with one text user message
and a text answer in `reward_model.ground_truth`. The converter keeps an existing `data_source` or uses
`ocr` by default. It keeps a text user message in `negative_prompt` or supplies a blank one. For Flow-GRPO
OCR files, it removes the legacy system message from both prompts. The converter drops cached prompt token IDs
so Qwen-Image 2.1 tokenizes the converted text. It preserves reward labels and sample metadata.

```bash
python "$recipe/prepare_ocr_data.py" --train /data/ocr/train.parquet \
    --val /data/ocr/test.parquet --output-dir /data/qwen21-ocr
export QWEN21_TRAIN_DATA=/data/qwen21-ocr/train.parquet
export QWEN21_VAL_DATA=/data/qwen21-ocr/val.parquet
export QWEN21_OUTPUT_DIR=/checkpoints/qwen21-ocr
export QWEN21_REWARD_MODEL_PATH=/models/Qwen3-VL-8B-Instruct
bash "$recipe/run_qwen_image_21_ocr_lora_v1.sh"
```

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
export QWEN21_TRAIN_DATA=/data/qwen21-edit/train.parquet
export QWEN21_VAL_DATA=/data/qwen21-edit/test.parquet
export QWEN21_OUTPUT_DIR=/checkpoints/qwen21-edit
bash "$recipe/run_qwen_image_21_edit_lora_v1.sh"
```

Both launchers default to four GPUs, FSDP2 with BF16 and CPU offload, 512 × 512 images, 40 sampling steps, and
20 updates. LoRA uses rank 64 and alpha 128 on the query, key, value, and output projections. Set
`QWEN21_RESOLUTION` or `QWEN21_UPDATES` to override the defaults. Append Hydra overrides to the launcher command.

The shared diffusion loop uses the Qwen-Image 2.1 prompt hook. vLLM-Omni prepares reference images and encodes prompts.

## Experiment settings

Use the prepared inputs above and set the checkpoint paths for the experiment. The following overrides select
the 200-step OCR run on eight GPUs. The training input contains 19,653 records, of which the launcher selects
7,200 with seed 42. The validation input contains 1,018 records.

```bash
QWEN21_UPDATES=200 QWEN21_SEED=42 QWEN21_RESOLUTION=512 \
    bash "$recipe/run_qwen_image_21_ocr_lora_v1.sh" \
    data.train_max_samples=7200 data.seed=42 data.train_batch_size=24 \
    actor_rollout_ref.actor.optim.lr=3e-4 \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=8 \
    actor_rollout_ref.actor.fsdp_config.offload_policy=false \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.actor.ppo_mini_batch_size=12 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=24 \
    actor_rollout_ref.rollout.n=16 actor_rollout_ref.rollout.agent.num_workers=8 \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=10 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=40 \
    reward.num_workers=2 +reward.models.ocr.rollout.response_length=4096 \
    trainer.n_gpus_per_node=8 trainer.save_freq=60 trainer.test_freq=20
```

The 200-step single-reference editing run used 19,000 training and 1,000 validation records, eight GPUs,
eight prompts with eight candidates each, learning rate `3e-4`, and 10 denoising steps for training.
It evaluated before the first update and every 50 steps with 40 denoising steps.

## Smoke test

Run `bash tests/special_e2e/run_diffusionnft_qwen_image_21.sh` for two trainer steps with random weights and synthetic
data. Set `NUM_REFERENCE_IMAGES=0` for text-to-image or `1` through `4` for editing.
