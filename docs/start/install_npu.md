# Installation (NPU)

Last updated: 12/28/2026

For NVIDIA GPU, see the {doc}`GPU installation guide <install>`. For AMD GPU, see the {doc}`ROCm installation guide <install_rocm>`. For Intel GPU, see the {doc}`Intel GPU installation guide <install_xpu>`. For Cambricon MLU, see the {doc}`MLU installation guide <install_mlu>`.

## Requirements

* **Python**: Version >= 3.11
* **CANN**: Version == 9.1.0
  * Reward `full_determinism` additionally needs CANN >= 9.2.0; the NPU smoke skips its two determinism cases on 9.1.0.

## Install

Supported devices: Ascend A2, A3, and A5.

```bash
git clone https://github.com/verl-project/verl-omni.git
cd verl-omni
```

1. Create a Python virtual environment

```bash
uv venv --python 3.12 --seed
source .venv/bin/activate
```

2. Install PyTorch

Install the CPU build first; otherwise later steps pull the CUDA build of `torch` from PyPI.

```bash
uv pip install --force-reinstall \
    torch==2.13.0+cpu torchvision==0.28.0+cpu torchaudio==2.11.0+cpu \
    --extra-index-url https://download.pytorch.org/whl/cpu/ \
    --index-strategy unsafe-best-match
uv pip install --force-reinstall torch-npu==2.13.0.post1 \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
    --extra-index-url https://download.pytorch.org/whl/cpu/ \
    --index-strategy unsafe-best-match
```

3. Install vLLM and vLLM-Ascend

Use `ASCEND_HOME_PATH` to select a custom CANN toolkit installation; otherwise,
the commands use the `latest` symlink. Load ATB from its own installation
directory rather than deriving its location from the toolkit path.

```bash
source "${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/set_env.sh"
source /usr/local/Ascend/nnal/atb/set_env.sh

cd ..
git clone --depth 1 -b v0.35.0 https://github.com/vllm-project/vllm.git
cd vllm
VLLM_TARGET_DEVICE=empty uv pip install -e ".[audio]"
uv pip uninstall -y triton || true
cd ..

# Clone instead of `git+https`: that path is under ~/.cache, which CANN's linker skips.
git clone https://github.com/vllm-project/vllm-ascend.git vllm-ascend
cd vllm-ascend
git checkout $(tr -d '[:space:]' < ../verl-omni/.github/vllm_ascend_pin.txt)
git submodule update --init --recursive
uv pip install -e . \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
    --extra-index-url https://download.pytorch.org/whl/cpu/ \
    --index-strategy unsafe-best-match
cd ..
uv pip install --reinstall --no-deps triton-ascend==3.6.0.post2 \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi
# Kernel operators vllm-ascend's worker init imports on Ascend A2/A3/950 —
# swap the -a2 suffix for your device's variant (-a3 / -a5).
uv pip install --no-deps "flash-linear-attention-npu-a2==26.9.1" \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi
cd verl-omni
```

The `uv pip install -e .` on vLLM-Ascend is a full source build:
`COMPILE_CUSTOM_KERNELS` defaults to `1`, compiling the `vllm_ascend_C` C++
extension and the AscendC custom-op package (`vllm_ascend/_cann_ops_custom`).
It needs the CANN environment sourced above plus `cmake` and a C++ toolchain,
and takes tens of minutes. If `npu-smi` is unreachable on the build host (for
example a CPU-only machine), export `SOC_VERSION` first — `ascend910b1` on A2,
`ascend910_9391` on A3 — or the build aborts with "Could not determine chip
type automatically via 'npu-smi'".

```{warning}
Setting `COMPILE_CUSTOM_KERNELS=0` installs vLLM-Ascend pure-python and skips
**both** compiled artifacts:

- `vllm_ascend_C`: sleep mode (colocated rollout `sleep`/`wake_up`) asserts
  with `camem allocator is not available` without it.
- the `_cann_ops_custom` aclnn-op package: Qwen2.5-VL-class reward engines
  fail with `aclnnAddRmsNormBias ... not in libopapi.so`, because that op is
  resolved from this package, not from stock CANN.

If you skipped compilation, `tests/npu_smoke/sync_npu_stack.sh` is the
reference recipe for building `vllm_ascend_C` (targeted cmake) and the
`add_rms_norm_bias` op (`csrc/build.sh --pkg`) after the fact. Prebuilt
vLLM-Ascend wheels ship both artifacts.
```

4. Install vLLM-Omni and VeRL-Omni

```bash
VLLM_OMNI_TARGET_DEVICE=npu \
    uv pip install "vllm-omni @ git+https://github.com/vllm-project/vllm-omni.git@$(cat .github/vllm_omni_pin.txt)"
uv pip install -e .
uv pip install --upgrade onnxruntime
```

### Extras

| Extra       | Adds                                                          | When                     |
| ----------- | ------------------------------------------------------------- | ------------------------ |
| `dev`       | `pytest`, `pre-commit`, …                                     | Local development / CI   |
| `ocr`       | `Levenshtein`                                                 | OCR reward               |

The CUDA `gpu` extra is not used on NPU. NPU recipes override the attention backend with `actor_rollout_ref.model.attn_backend=_native_npu`.

## Post-Installation Verification

```bash
python -c "from importlib.metadata import version; import torch, torch_npu; print('torch', torch.__version__, '| torch-npu', version('torch-npu'), '| NPU', torch.npu.is_available())"
python -c "import vllm; print('vllm', vllm.__version__)"
python -c "import triton; from triton.backends import backends; print('triton', triton.__version__, sorted(backends))"
python -c "from importlib.metadata import version; import vllm_ascend; print('vllm-ascend', version('vllm-ascend'))"
python -c "import vllm_ascend.vllm_ascend_C; print('vllm_ascend_C ok')"
python -c "import os, vllm_ascend; p = os.path.join(os.path.dirname(vllm_ascend.__file__), '_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so'); assert os.path.exists(p), f'missing aclnn op library: {p}'; print('aclnn custom ops ok')"
python -c "from importlib.metadata import version; import vllm_omni; print('vllm-omni', version('vllm-omni'))"
python -c "import verl; print('verl', verl.__version__)"
python -c "import verl_omni; print('VeRL-Omni ready')"
```

## MiniMax H3 VeOmni on A5

Start with the NPU environment above and the A5 build of
`flash-linear-attention-npu`. From the repository root, install the
pinned VeOmni release without replacing the Ascend PyTorch stack. Install
[ImageBind](../examples/minimax_h3/flowgrpo_trainer_minimax_h3.md#install-reward-dependencies)
separately for the H3 reward.

```bash
uv pip install diffusers==0.43.0 'peft>=0.22.0' 'blobfile>=3.0.0' timm
veomni_pin="$(tr -d '[:space:]' < .github/veomni_pin.txt)" &&
    uv pip install --no-deps "veomni @ git+https://github.com/ByteDance-Seed/VeOmni.git@${veomni_pin:?}"
uv pip install 'setuptools<82' \
  'git+https://github.com/facebookresearch/ImageBind.git@53680b02d7e37b19b124fa37bae4b6c98c38f5be' \
  'git+https://github.com/facebookresearch/pytorchvideo.git@6cdc929315aab1b5674b6dcf73b16ec99147735f'
```

Follow the [H3 recipe](../examples/minimax_h3/flowgrpo_trainer_minimax_h3.md)
to prepare the model, CLAP and ImageBind checkpoints, and `train.parquet` and
`test.parquet`. Adjust the paths below and use a trusted H3 checkpoint because
the rollout loads Python code from its VAE.

This example runs two synchronous V1 steps on six A5 NPUs. Each step samples
four responses per prompt for six prompts. At TP=2, `free_cache_engine=True`
releases rollout memory before the actor recomputes log probabilities.

```bash
MODEL_PATH=/inputs/MiniMax-H3/FL2VA DATA_DIR=/inputs/data \
CLAP_MODEL_PATH=/inputs/clap IMAGEBIND_MODEL_PATH=/inputs/imagebind_huge.pth \
OUTPUT_DIR=/outputs TRAIN_ENGINE=veomni NUM_GPUS=6 ACTOR_SP=1 \
ROLLOUT_TP=2 TEXT_ENCODER_TP=2 INFER_STEPS=4 TOTAL_TRAINING_STEPS=2 \
bash examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_v1_npu.sh \
  data.train_batch_size=6 actor_rollout_ref.rollout.n=4 \
  actor_rollout_ref.actor.ppo_mini_batch_size=6 \
  actor_rollout_ref.rollout.algo.sde_window_size=1 \
  'actor_rollout_ref.rollout.algo.sde_window_range=[1,3]' \
  +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.trust_remote_code=True \
  actor_rollout_ref.rollout.free_cache_engine=True \
  trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq=1 \
  trainer.max_actor_ckpt_to_keep=2 trainer.resume_mode=disable 'trainer.logger=[console]'
```

## Docker

Use [`docker/Dockerfile.npu`](https://github.com/verl-project/verl-omni/blob/main/docker/Dockerfile.npu)
for all supported Ascend devices. The image includes CANN, `torch-npu`,
`vllm-ascend`, and `vllm-omni`.

### Build

Pass `BASE_IMAGE` and `SOC_VERSION` from the same row, and set
`FLA_NPU_PACKAGE` to the row's `flash-linear-attention-npu-<variant>`
(`a2`/`a3`/`a5`, same version). The Dockerfile has a
single `FROM`, so the build pulls only that image. Omitting both build args
uses the A3 row.

| Device | `BASE_IMAGE` | `SOC_VERSION` |
| --- | --- | --- |
| A2 | `quay.io/ascend/cann:9.1.0-910b-ubuntu22.04-py3.12` | `ascend910b1` |
| A3 | `quay.io/ascend/cann:9.1.0-a3-ubuntu22.04-py3.12` | `ascend910_9391` |
| A5 | `quay.io/ascend/cann:9.1.0-950-ubuntu22.04-py3.12` | `ascend950dt_9582` |

Other CANN versions, operating systems, and Python versions are listed in the
[Ascend CANN container image tags](https://github.com/Ascend/cann-container-image/blob/main/supported_tags.md).
Use `quay.io/ascend/cann:<tag>` as `BASE_IMAGE`, and keep `SOC_VERSION` aligned
with the chip series in that tag.

Example for A5:

```bash
BASE_IMAGE=quay.io/ascend/cann:9.1.0-950-ubuntu22.04-py3.12
SOC_VERSION=ascend950dt_9582
IMAGE=verl-omni:npu-a5

docker build \
  -f docker/Dockerfile.npu \
  --build-arg BASE_IMAGE=$BASE_IMAGE \
  --build-arg SOC_VERSION=$SOC_VERSION \
  -t $IMAGE \
  .
```

### Run

The host needs the Ascend driver and firmware compatible with CANN 9.1.0.
Use the command matching your machine, and adjust the `davinci` range to the
NPUs you want to expose.

A2:

```bash
DEVICES=""
for i in {0..7}; do DEVICES+=" --device=/dev/davinci$i"; done

docker run -it \
  --name verl_omni_npu \
  --network host \
  --ipc host \
  $DEVICES \
  --device=/dev/davinci_manager \
  --device=/dev/devmm_svm \
  --device=/dev/hisi_hdc \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /home:/home \
  verl-omni:npu-a2 \
  bash
```

A3:

```bash
DEVICES=""
for i in {0..15}; do DEVICES+=" --device=/dev/davinci$i"; done

docker run -it \
  --name verl_omni_npu \
  --network host \
  --ipc host \
  $DEVICES \
  --device=/dev/davinci_manager \
  --device=/dev/devmm_svm \
  --device=/dev/hisi_hdc \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /home:/home \
  verl-omni:npu-a3 \
  bash
```

A5:

```bash
DEVICES=""
for i in {0..7}; do DEVICES+=" --device=/dev/davinci$i"; done

docker run -it \
  --name verl_omni_npu \
  --network host \
  --ipc host \
  $DEVICES \
  --device=/dev/davinci_manager \
  --device=/dev/hisi_hdc \
  --device=/dev/ummu \
  --device=/dev/uburma \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /home:/home \
  verl-omni:npu-a5 \
  bash
```

Inside the container, run the [post-installation checks](#post-installation-verification).

## Example: Qwen-Image FlowGRPO training in Docker

This walkthrough follows the [FlowGRPO NPU quickstart](flowgrpo_quickstart_npu.md) using the OCR dataset and `examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_npu.sh`.

Use the NPU image and the NPU-specific recipe options. NPU recipes should override the attention backend with:

```bash
actor_rollout_ref.model.attn_backend=_native_npu
```

### 1. Launch the interactive container

Use the Docker launch command above.

### 2. Prepare the OCR dataset inside the container

```bash
export WORKSPACE=${WORKSPACE:-$HOME}
mkdir -p $WORKSPACE/data/ocr

# Obtain raw train.txt / test.txt from the Flow-GRPO repo:
# https://github.com/yifan123/flow_grpo/tree/main/dataset/ocr
# Place them under $WORKSPACE/data/ocr/, then preprocess:

python3 examples/flowgrpo_trainer/data_process/qwenimage_ocr.py \
  --input_dir $WORKSPACE/data/ocr \
  --output_dir $WORKSPACE/data/ocr/qwen_image
```

### 3. Optional: Set W&B credentials

```bash
export WANDB_API_KEY=<your_wandb_api_key>
```

### 4. Run FlowGRPO training

```bash
bash examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_npu.sh
```

If you run the training command manually, make sure to include the NPU-specific Hydra override:

```bash
actor_rollout_ref.model.attn_backend=_native_npu
```

The script launches `python3 -m verl_omni.trainer.main_diffusion` (the
deprecated v0 trainer — this NPU launcher keeps v0 until an NPU V1 recipe for
Qwen-Image FlowGRPO lands; expect a `DeprecationWarning` at launch) with FlowGRPO + `vllm_omni` rollout and OCR reward (`compute_score_ocr`). Checkpoints are written to:

```bash
checkpoints/flow_grpo/qwen_image_ocr_lora
```
