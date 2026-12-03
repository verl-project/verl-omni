# MAGI-2 Preview DiffusionNFT

This example integrates MAGI-2 Preview with the VeRL-Omni DiffusionNFT V1 trainer. It uses the native vLLM-Omni MAGI-2 pipeline for rollout, FSDP2 for training, LoRA adapters for policy updates, and native ImageBind audio-video scoring.

The recipe is synchronous and uses the `default` adapter for training and the `old` adapter for rollout. It does not use rollout log-probabilities.

## Requirements

- A working VeRL-Omni environment with the repository's pinned vLLM-Omni dependencies
- Linux with NVIDIA GPU support
- FSDP2 and BF16-capable hardware
- The complete MAGI-2 Preview model repository
- Training and validation parquet files
- An ImageBind checkpoint compatible with the native ImageBind reward executor
- Sufficient storage and GPU memory for the MAGI-2 model, rollout, training, and reward workloads

The full MAGI-2 repository is large (approximately 274 GiB in the investigated checkpoint layout). Plan storage and model staging before attempting a real run.

## Checkpoint layout

`MODEL_PATH` must point to the root of the complete MAGI-2 repository, not just its `preview` directory.

The launcher checks for the following files:

```text
MODEL_PATH/
├── preview/
│   └── model.safetensors.index.json
├── text_encoder/
│   └── model.safetensors.index.json
├── vae/
│   └── Wan2.2_VAE.pth
├── turbo_vae/
│   ├── TurboV3-Wan22-TinyShallow_7_7.json
│   └── checkpoint.ckpt
└── stable-audio-open-1.0/
    ├── model_config.json
    └── model.safetensors
```

The preview transformer weights are loaded through the checkpoint index and its referenced safetensors shards. Keep the original shard layout intact.

Set `MODEL_PATH` to the directory containing all these subdirectories.

The launcher uses `$MODEL_PATH/text_encoder` as `actor_rollout_ref.model.tokenizer_path`; keep `MODEL_PATH` pointed at the checkpoint root.

## Dataset

The launcher accepts separate training and validation parquet files through `TRAIN_FILE` and `VAL_FILE`.

The MAGI-2 agent loop extracts text from the raw prompt messages and forwards it as the MAGI-2 prompt. Use a `prompt` column containing message data with a `role` and text `content`. For example:

```python
[
    {
        "role": "user",
        "content": "Describe the scene to generate."
    }
]
```

The default VeRL dataset prompt key is `prompt`. The recipe's MAGI-2 prompt path is text-oriented; do not assume that arbitrary image, audio, or video columns in a parquet file are automatically passed through as MAGI-2 conditioning inputs.

The generated audio-video output is scored by ImageBind. The training and validation files must be compatible with the configured VeRL dataset and trainer.

## LoRA and training constraints

The recipe registers the `Magi2PreviewTransformer` architecture with the `magi2_diffusion_nft` algorithm.

The launcher configures:

- FSDP2 training
- BF16 model dtype
- Ulysses sequence parallelism set to `1`
- `Magi2TransformerLayer` as the FSDP wrapping class
- The `default` and `old` policy-state adapters
- `old` as the rollout adapter
- DiffusionNFT loss
- Direct-preference training with online samples
- Synchronous V1 trainer mode

The MAGI-2 adapter uses an explicit `target_parameters` list rather than generic module-name targeting. The launcher therefore sets `target_modules=[]`.

The configured parameter targets are:

```text
linear_g.weight
linear_qkv.weight
linear_proj.weight
up_gate_proj.weight
down_proj.weight
split_linear.weight
merge_linear.weight
shared_expert_fc1.weight
shared_expert_fc2.weight
modality_specific_shared_expert_fc1.weight
modality_specific_shared_expert_fc2.weight
```

Some grouped MAGI-2 linear parameters are wrapped with shared LoRA factors across their stacked dimensions. This should not be interpreted as independent LoRA factors for every routed expert.

The current adapter does not support loading a pretrained LoRA adapter or merging the adapter into the base model. Keep `lora.merge=False`.

## ImageBind reward

The recipe uses the native ImageBind executor and `MultiVisualRewardManager`.

The ImageBind reward function is configured with:

- Backend: `native`
- Scoring function: `compute_score_native`
- Mode: `audio_video`
- Required reward: `true`
- Weight: `1.0`
- Aggregation: `weighted_sum`

The launcher disables the ordinary reward model and configures the multi-reward manager with its placeholder custom reward function. ImageBind supplies the actual configured reward.

`IMAGEBIND_BUNDLE_INDEX` selects the logical bundle index in the reward-pool placement configuration. It is not a CUDA device ordinal.

The ImageBind scorer consumes generated media artifacts supplied by the rollout path. This configuration does not establish that arbitrary input media columns in the training parquet are supported.

## Configure and launch

Run the script from the repository root.

Set the required environment variables before launching:

```bash
export MODEL_PATH=/path/to/full/MAGI-2
export TRAIN_FILE=/path/to/train.parquet
export VAL_FILE=/path/to/validation.parquet
export IMAGEBIND_MODEL_PATH=/path/to/imagebind_huge.pth
export IMAGEBIND_BUNDLE_INDEX=0
export LORA_RANK=16
export LORA_ALPHA=16
export ROLLOUT_N=4
```

The rank, alpha, rollout count, and bundle index above are example values. Select values appropriate for the available hardware and reward-pool configuration.

Launch:

```bash
bash examples/diffusionnft_trainer/magi2/run_magi2_diffusion_nft_v1.sh
```

The script validates the required environment variables and checks that the parquet files, ImageBind checkpoint, and required MAGI-2 checkpoint files exist before starting the trainer.

Additional Hydra overrides can be passed after the script name:

```bash
bash examples/diffusionnft_trainer/magi2/run_magi2_diffusion_nft_v1.sh trainer.total_training_steps=10
```

The launcher uses:

```text
verl_omni.trainer.main_diffusion_v1
trainer.use_v1=true
trainer.v1.trainer_mode=sync
```

The old-policy schedule is `delayed_linear_to_0_999`, with an update interval of two steps.

## Validation status

The integration has been checked through code-level and synthetic CPU validation, including:

- MAGI-2 adapter registration and configuration validation
- LoRA target-parameter configuration
- FSDP2 configuration, wrap-target selection, and mocked LoRA parameter collection
- Synthetic rollout-capture metadata handling
- MAGI-2 agent-loop behavior
- Hydra configuration composition
- Launcher Bash syntax

These checks validate configuration and selected integration paths. They do not establish successful full-model execution.

TQ field projection and TransferQueue integration tests were not run because the `transfer_queue` dependency was unavailable in the validation environment; TQ integration remains unverified.

The following still require suitable hardware, real checkpoints, and datasets:

- Loading the complete MAGI-2 checkpoint
- Native vLLM-Omni MAGI-2 rollout
- Distributed FSDP2 training
- ImageBind model loading and generated audio-video scoring
- End-to-end DiffusionNFT training and validation

Treat this recipe as an integration under development until those hardware-level checks have been completed.
