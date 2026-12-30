# Fish Realtime1-Mini-Thinker on AudioMCQ

Last updated: 12/30/2026.

This recipe trains [Fish Realtime1-Mini-Thinker](https://huggingface.co/fishaudio/realtime1-mini-thinker)
on speech and environmental sounds with text answers. The default script updates rank-16 LoRA
adapters on the attention projections of the language model. The audio encoder and projection
stay frozen. vLLM-Omni samples four replies per question with merged weights.
The actor and sampler share the Fish frontend and causal encoder. The policy uses one
sequence per micro-batch to isolate recurrent state. No ATD, MTP or speech synthesis is needed.

## Prepare data

Install the GPU environment with the audio, omni and fa2 extras and `flash-linear-attention`. Download the Thinker checkpoint
and the [AudioMCQ training set](https://huggingface.co/datasets/Harland/AudioMCQ-StrongAC-GeminiCoT)
including its referenced audio files. Run from the repository root. The converter groups by
recording before splitting and omits the reference reasoning from the model input.

```bash
export MODEL_PATH=/data/realtime1-mini-thinker
python examples/gspo_trainer/data_process/audiomcq.py \
    --input-jsonl /data/AudioMCQ/data.jsonl --audio-root /data/AudioMCQ \
    --output-dir /data/fish-mcq --validation-size 64 --seed 42 --letter-only
export TRAIN_FILE=/data/fish-mcq/train.parquet
export VAL_FILE=/data/fish-mcq/validation.parquet
```

## Run with LoRA

The default uses eight GPUs, eight questions per update, and 50 updates. For a short check
without W&B, run

```bash
bash examples/grpo_trainer/fish_realtime1/run_audiomcq.sh \
    trainer.total_training_steps=3 trainer.logger='["console"]' \
    trainer.val_before_train=false trainer.test_freq=3 trainer.save_freq=-1
```

Use a fresh output directory for the full experiment. With W&B configured, run

```bash
bash examples/grpo_trainer/fish_realtime1/run_audiomcq.sh \
    trainer.default_local_dir=/data/checkpoints/fish-mcq
```

The AudioMCQ scorer accepts the correct letter or exact choice text inside an
`<answer>` tag. Inspect held-out `content_correct` alongside `format_valid` to distinguish
answer quality from formatting. Compare the mean training reward with
`rollout_corr/logprob_abs_diff_mean` and `rollout_corr/logprob_abs_diff_max` on response tokens.
Validation uses greedy decoding at step zero and every five updates.

## Train the full Thinker

Use an eight-GPU node and install `torchao==0.18.0` in the training environment.
The full recipe uses FSDP2 and BF16 AdamW with stochastic rounding for small updates.
It trains the audio encoder, both projection layers and the language model together.
Each step samples eight completions for each of 16 questions and performs one optimizer
update with a learning rate of 1e-6. Token-level importance weights are capped at 2.
Both KL terms are disabled.

Prepare a fresh split from the full manifest. This prompt allows reasoning and requests
the final answer in an answer tag. Check the converter's dropped-row counts before training.

```bash
python examples/gspo_trainer/data_process/audiomcq.py \
    --input-jsonl /data/AudioMCQ/data.jsonl --audio-root /data/AudioMCQ \
    --output-dir /data/fish-full --validation-size 256 --seed 42
export TRAIN_FILE=/data/fish-full/train.parquet VAL_FILE=/data/fish-full/validation.parquet
bash examples/grpo_trainer/fish_realtime1/run_audiomcq_full.sh \
    trainer.default_local_dir=/data/checkpoints/fish-full
```

The Fish template opens the thinking block. The scorer awards 0.05 for closing it after
nonempty reasoning, 0.15 for a single nonempty answer tag, and 0.80 for correct content.
It accepts an option letter, the choice text, or a matching label and text such as
`B. A teenage girl`. A bare correct answer can earn content credit.

For the validation accuracy curve, select
`val-core/Harland/AudioMCQ-StrongAC-GeminiCoT/acc/mean@1` in W&B.
This metric counts correct answers independently of format credit.
Validation runs before training and every five steps through step 100.
The script saves sharded checkpoints every 25 steps.
