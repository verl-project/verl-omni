# Vidu S3 Editing Mini with DiffusionNFT

This recipe uses a BF16 FSDP2 LoRA actor and one device per vLLM-Omni rollout replica. The actor predicts the entire clip at a sampled noise level. Only the recorded inputs to the final Euler step extend the history for later chunks. VideoAlign scores watermarked previews decoded from the backbone latents.

Use a vLLM-Omni checkout with the M1 differentiable Editing interfaces (see [#1190](https://github.com/verl-project/verl-omni/pull/1190)) and a complete local Editing Mini snapshot with the text encoder and video codecs. The default launcher uses two logical Ascend devices, five frames per edit and two rollouts per instruction.

Each input JSONL record contains a `prompt`, a source `video` and one or two `reference_images`. Media paths are resolved relative to the JSONL and must be visible to all workers.

```bash
recipe=examples/diffusionnft_trainer/vidu_s3
python "$recipe/prepare_editing_data.py" train.jsonl "$TRAIN_FILE"
python "$recipe/prepare_editing_data.py" val.jsonl "$VAL_FILE"
bash "$recipe/run_editing_mini_a3.sh"
```

Set `MODEL_PATH` to the Vidu snapshot, `VIDEO_REWARD_PATH` to the VideoReward checkpoint and `REWARD_BASE_PATH` to the Qwen2-VL-2B-Instruct processor and config. The launcher accepts Hydra overrides after the script name.
