# Qwen-Image-2.1 FlowGRPO with VeOmni

Last updated: 12/23/2026.

Train the base Qwen-Image-2.1 text-to-image transformer with full-weight FlowGRPO.
The synchronous v1 trainer uses VeOmni FSDP2 for the actor and optional reference model
and vLLM-Omni for rollout. The text encoder and VAE stay frozen.

## Connect VeOmni

Follow the [GPU](../../../docs/start/install.md) or [Ascend](../../../docs/start/install_npu.md)
installation guide. Use a VeOmni build that includes the native Qwen-Image-2.1 transformer.
The CPU tests used [this VeOmni revision](https://github.com/zpl1n/VeOmni/tree/e541aa140bced5f8304ccd717133bb9bb0e83508).
Install the same checkout and its dependencies in the trainer's Python environment on each Ray node.
Use `--no-deps` to preserve the pinned Torch and vLLM versions once the dependencies are available.

```bash
export VEOMNI_DIR=/path/to/VeOmni
uv pip install --no-deps -e "$VEOMNI_DIR"
python3 -c 'import veomni; print(veomni.__file__)'
python3 -c 'from veomni.models.diffusers.qwen_image21.qwen_image21_transformer.modeling_qwen_image21_transformer import QwenImage21Transformer2DModel'
```

## Checkpoint and data

`MODEL_PATH` must name a local **base**, non-Turbo diffusers checkpoint with:

```text
model_index.json          # _class_name: QwenImage21Pipeline
transformer/              # QwenImage21Transformer2DModel, base model weights
scheduler/
processor/                # Qwen3-VL processor, tokenizer and chat template
text_encoder/             # Qwen3-VL
vae/                      # AutoencoderKLQwenImage21
```

The tokenizer lives under `processor/`. The launch script sets `model.tokenizer_path` accordingly
and supplies `prompt_template.jinja`. The template renders one user message with the 2.1 system
instruction, replacing any old Qwen-Image system instruction in the dataset. This preserves the
checkpoint's exact text template while tokenization stays in the diffusion agent loop.

Each Parquet row needs a `prompt` with one user message and an optional system message.
Set `reward_model`, `data_source`, and `extra_info` to match the scorer. For the default
JPEG compressibility check, set `data_source` to `jpeg_compressibility`. For OCR training,
prepare OCR data with the existing preprocessor and use the reward overrides below.

```bash
python3 examples/flowgrpo_trainer/data_process/qwenimage_ocr.py \
  --input_dir /path/to/raw/ocr --output_dir /path/to/data/qwen_image_21
```

## Run

Set the checkpoint and data paths and run the GPU recipe from the repository root.

```bash
export MODEL_PATH=/path/to/Qwen-Image-2.1
export TRAIN_FILES=/path/to/data/train.parquet
export VAL_FILES=/path/to/data/test.parquet
export NUM_GPUS=4
bash examples/flowgrpo_trainer/qwen_image_21/run_qwen_image_21_veomni.sh
```

For Ascend, source CANN and ATB, then use the NPU entry point with the same path variables.

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 NUM_NPUS=2 bash examples/flowgrpo_trainer/qwen_image_21/run_qwen_image_21_veomni_npu.sh
```

For an OCR reward on four GPUs, point the data variables to the OCR Parquet files and run

```bash
REWARD_FUNCTION_PATH=verl_omni/utils/reward_score/genrm_ocr.py \
REWARD_FUNCTION_NAME=compute_score_ocr \
bash examples/flowgrpo_trainer/qwen_image_21/run_qwen_image_21_veomni.sh \
  reward.reward_model.enable=true \
  reward.reward_model.model_path=Qwen/Qwen3-VL-8B-Instruct \
  reward.reward_model.rollout.name=vllm \
  reward.reward_model.rollout.tensor_model_parallel_size=4
```

Trailing arguments override recipe defaults. The total device count (`NUM_GPUS` or `NUM_NPUS`)
must be divisible by `NUM_NODES`.

## Training path

```mermaid
flowchart LR
    A[Parquet messages] --> B[Diffusion agent loop: template and token IDs]
    B --> C[vllm-omni: frozen Qwen3-VL + 2.1 DiT + SDE]
    C --> D[RGB preview + reward + grouped advantages]
    C --> E[fp32 trajectory, timesteps, old logprobs, text embeddings]
    D --> F[VeOmni actor: replay likelihoods + FlowGRPO loss]
    E --> F
    F --> G[Backward + FSDP2 optimizer]
    G --> H[Transformer weight synchronization]
    H --> C
```

The rollout and actor adapters register as `(QwenImage21Pipeline, flow_grpo)`. They share a schedule
based on the unpatched `(H/16) × (W/16)` latent grid. Each target image slot in `img_mask` represents
four latent tokens. Prompt features come from Qwen3-VL **before its final normalization**, with system
tokens removed. Replay unpads each prompt before joint RoPE, then uses the target-image prediction
and the stored next latent to recompute log probabilities. The existing FlowGRPO loss, reward loop,
and weight-transfer mechanism remain the training path.

The VAE emits RGBA; this T2I recipe exposes its RGB channels to rewards and previews. Native latents
are preserved for replay. No denoising KV cache is used, so rollout and training both recompute the
transformer prediction at each step.

First-version constraints: `true_cfg_scale=1`, resolutions divisible by 32, Ulysses/SP=1,
full weights, no Turbo/custom sigma grids, no image editing, no step execution, and no prompt cache.
Use `rollout.n` for multiple samples; each engine request produces one image. Micro-batches default
to one; larger training batches are replayed row by row to preserve each prompt's token geometry.

Checkpoint publishing uses the existing [model merger](../../../docs/start/model_merger.md).
The architecture registry includes `QwenImage21Pipeline`; native VeOmni config metadata is accepted
without relaxing transformer geometry or weight-schema checks. Run publishing on Linux: the merger's
atomic output-directory publication requires `renameat2`.

## Validation

Run the CPU adapter and checkpoint checks with the adapted VeOmni installed.

```bash
TORCH_COMPILE_DISABLE=1 TORCHINDUCTOR_DISABLE=1 pytest -q \
  tests/pipelines/test_qwen_image_21_flow_grpo_on_cpu.py \
  tests/model_merger/test_architectures_on_cpu.py \
  -k 'qwen_image_21 or veomni_checkpoint or registry_covers'
```

Run one of the following two-step smoke tests in a fresh shell. The scripts build a tiny
random checkpoint and dummy data locally. They exercise rollout, reward, actor and reference
replay, optimizer updates and weight synchronization. Use real weights and a task-specific
reward to evaluate training quality.

```bash
NUM_GPUS=4 bash tests/special_e2e/run_flowgrpo_qwen_image_21_veomni.sh
DEVICE_NAME=npu NUM_NPUS=2 bash tests/special_e2e/run_flowgrpo_qwen_image_21_veomni.sh
```
