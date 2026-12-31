# Fish Realtime1-Mini-Thinker on AudioMCQ

Last updated: 12/30/2026.

This recipe trains the full [Fish Realtime1-Mini-Thinker](https://huggingface.co/fishaudio/realtime1-mini-thinker)
on audio questions with text answers. FSDP2 updates the audio encoder, projections and language
model. Single-stage vLLM-Omni handles rollout with tensor parallel size 4. The recipe uses
one sequence per actor micro-batch to isolate recurrent state. It does not use MTP or speech synthesis.

This is a single-turn recipe. The pinned version of `verl` may log
`falling back to vldefault` for `fish_omni`. The generic multimodal token builder calls
the Fish processor to expand audio placeholders.

## Prepare the environment and data

Run from the repository root. The tested setup uses eight H100 80 GB GPUs. Install the
GPU, Omni, audio and FlashAttention extras with the following dependencies. The optimizer
uses the private `torchao.optim._AdamW` API for BF16 stochastic rounding.

```bash
uv pip install -e ".[gpu,omni,audio,fa2]" flash-linear-attention==0.6.2 torchao==0.18.0
```

Download the Thinker checkpoint and the [AudioMCQ manifest](https://huggingface.co/datasets/Harland/AudioMCQ-StrongAC-GeminiCoT)
with its referenced audio files. Adjust the paths below. Use a fresh output directory and
check the dropped-row counts. The converter groups by recording before splitting and excludes
reference reasoning from the prompt. The recipe loads audio at 16 kHz.

```bash
export MODEL_PATH=/data/realtime1-mini-thinker
python examples/gspo_trainer/data_process/audiomcq.py \
    --input-jsonl /data/AudioMCQ/data.jsonl --audio-root /data/AudioMCQ \
    --output-dir /data/fish-full --validation-size 256 --seed 42
export TRAIN_FILE=/data/fish-full/train.parquet
export VAL_FILE=/data/fish-full/validation.parquet
```

## Run GRPO

For a two-step smoke test with console logging and a small validation set, run

```bash
bash examples/grpo_trainer/fish_realtime1/run_fish_realtime1_grpo_audiomcq.sh \
    trainer.logger='["console"]' trainer.val_before_train=false trainer.total_training_steps=2 \
    trainer.save_freq=-1 data.train_max_samples=48 data.val_max_samples=8 \
    trainer.test_freq=2 data.max_response_length=256
```

To reproduce the 100-step AudioMCQ run, configure W&B and choose a fresh checkpoint
directory. The run used two data loader workers and skipped prompt length filtering.
For other datasets, keep the launcher's default filtering enabled by omitting
`data.filter_overlong_prompts=false`.

```bash
bash examples/grpo_trainer/fish_realtime1/run_fish_realtime1_grpo_audiomcq.sh \
    data.filter_overlong_prompts=false data.dataloader_num_workers=2 \
    trainer.default_local_dir=/data/checkpoints/fish-full
```

Each update uses 16 questions with eight samples each and a learning rate of 1e-6.
Both KL terms are disabled. Token-level importance weights are capped at 2. Monitor
`rollout_corr/logprob_abs_diff_mean` and `rollout_corr/logprob_abs_diff_max` to compare
rollout and actor log probabilities on response tokens.

## Reward and validation

The Fish template opens the thinking block. The scorer awards 0.05 for closing it after
nonempty reasoning, 0.15 for a single nonempty answer tag, and 0.80 for correct content.
It accepts an option letter, the choice text, or a matching label and text such as
`B. A teenage girl`. A bare correct answer can earn content credit. Extra, nested or
incomplete answer tags in the final response forfeit both format and content credit.

For the validation accuracy curve, select
`val-core/Harland/AudioMCQ-StrongAC-GeminiCoT/acc/mean@1` in W&B.
This metric counts correct answers independently of format credit.
Validation runs before training and every five steps through step 100.
The script saves sharded checkpoints every 25 steps.
