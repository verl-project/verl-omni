# Installation (Intel GPU)

Last updated: 12/30/2026

For NVIDIA GPU, see the {doc}`GPU installation guide <install>`. For Ascend NPU, see the {doc}`NPU installation guide <install_npu>`. For AMD GPU, see the {doc}`ROCm installation guide <install_rocm>`. For Cambricon MLU, see the {doc}`MLU installation guide <install_mlu>`.

## Requirements

* **Python**: Version >= 3.11 (the image ships 3.12)
* **GPU**: Intel Arc Pro B-series; validated on Arc Pro B60 and B70
* **Host**: Linux with the Intel GPU kernel driver loaded, so the devices appear under `/dev/dri`

## Install

On Intel GPU the Docker image is the supported path. It builds on vLLM's official
XPU image, which already ships torch for XPU, oneCCL, the Intel GPU user-mode
driver and vLLM 0.35.0.
That image runs Python 3.14; `pyproject.toml`'s `override-dependencies` replaces the verl pin's
`tensordict<=0.10.0` cap with `tensordict>=0.11.0` on every platform, so CI exercises the same range
(0.11.0 is the first release with Python 3.14 wheels).

```bash
git clone https://github.com/verl-project/verl-omni.git
cd verl-omni
docker build -f docker/Dockerfile.xpu -t verl-omni:xpu .
```

Behind a proxy, add `--build-arg http_proxy=... --build-arg https_proxy=...`.
Build context is controlled by the repo-root [`.dockerignore`](https://github.com/verl-project/verl-omni/blob/main/.dockerignore).

### Build arguments

| Argument       | Default                                              | Purpose                                         |
| -------------- | ---------------------------------------------------- | ----------------------------------------------- |
| `BASE_IMAGE`   | `vllm/vllm-openai-xpu:v0.35.0`                       | torch for XPU, oneCCL, Intel GPU driver, vLLM   |
| `VERL_GIT_REF` | [`.github/verl_pin.txt`](../../.github/verl_pin.txt) | verl commit to install                          |

### Install into an existing vLLM XPU environment

The same steps work in any environment that already has `vllm==0.35.0+xpu`.
Pin the XPU builds first, so the resolver cannot replace them with CUDA or CPU wheels:

```bash
python3 - > /tmp/xpu-constraints.txt <<'PY'
from importlib.metadata import version, PackageNotFoundError
for pkg in ("torch", "torchvision", "torchaudio", "triton", "triton-xpu", "vllm", "vllm-xpu-kernels"):
    try:
        print(f"{pkg}=={version(pkg)}")
    except PackageNotFoundError:
        pass
PY
export UV_CONSTRAINT=/tmp/xpu-constraints.txt VLLM_OMNI_TARGET_DEVICE=xpu
uv pip install --no-deps "verl @ git+https://github.com/verl-project/verl.git@$(cat .github/verl_pin.txt)"
uv pip install -e ".[xpu]"
```

Then set the oneCCL variables the image sets, before starting Ray or a training run:

```bash
export CCL_SYCL_ALLGATHERV_TMP_BUF=1 CCL_SYCL_ALLREDUCE_TMP_BUF=1 \
       CCL_SYCL_REDUCE_SCATTER_TMP_BUF=1 CCL_SYCL_BROADCAST_TMP_BUF=1
```

They stop oneCCL from caching IPC handles of freed buffers, which leaks host
memory on multi-GPU runs. If `libccl.so.1` fails to import, add the environment's
`lib` directory (for example `/opt/venv/lib`) to `LD_LIBRARY_PATH`.

## Dependencies

The `xpu` extra is required on Intel GPU. It installs
[`verl-hardware-plugin`](https://github.com/verl-project/verl-hardware-plugin),
which registers the Intel platform with verl. Without it verl does not detect
the GPU and falls back to NCCL. It also installs `dpctl`, which Ray uses to
count Intel GPUs; without it Ray reports no GPU resources.

| Extra      | Install                         | When needed                    |
| ---------- | ------------------------------- | ------------------------------ |
| Intel GPU  | `uv pip install -e ".[xpu]"`    | Always on Intel GPU            |
| OCR reward | `uv pip install -e ".[ocr]"`    | Training with OCR-based reward |

## Run

```bash
export REPO=/path/to/verl-omni
export WORKSPACE=$HOME

mkdir -p \
  "$WORKSPACE/data" \
  "$WORKSPACE/checkpoints" \
  "$HOME/.cache/huggingface"

docker run -it --rm \
  --ipc=host \
  --device=/dev/dri \
  -v /dev/dri/by-path:/dev/dri/by-path \
  --group-add="$(getent group render | cut -d: -f3)" \
  -v "$REPO:/workspace/verl-omni" \
  -v "$WORKSPACE/data:$WORKSPACE/data" \
  -v "$WORKSPACE/checkpoints:$WORKSPACE/checkpoints" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -e WORKSPACE="$WORKSPACE" \
  -e HF_HOME=/root/.cache/huggingface \
  -e WANDB_API_KEY="${WANDB_API_KEY:-}" \
  -w /workspace/verl-omni \
  verl-omni:xpu \
  bash
```

`--device=/dev/dri` passes the device nodes but not `/dev/dri/by-path`, which
oneCCL reads under Docker's default seccomp profile. Without that mount the
first FSDP collective fails with
`oneCCL: ze_fd_manager.cpp:144 init_device_fds: EXCEPTION: opendir failed: could not open device directory`.

To use a subset of GPUs, set `ZE_AFFINITY_MASK` (for example `-e ZE_AFFINITY_MASK=0,1`),
the Intel counterpart of `CUDA_VISIBLE_DEVICES`.

## Post-Installation Verification

```bash
xpu-smi discovery
python -c "import torch; print('torch', torch.__version__, '| XPU', torch.xpu.is_available(), torch.xpu.device_count())"
python -c "from verl.utils.distributed.device import get_device_name, get_nccl_backend; print('verl', get_device_name(), get_nccl_backend())"
python -c "from vllm.platforms import current_platform; print('vllm', current_platform.device_type)"
python -c "from vllm_omni.platforms import current_omni_platform; print('vllm-omni', current_omni_platform.device_type)"
python -c "import verl_omni; print('VeRL-Omni ready')"
```

verl should report `xpu xccl`, and both vLLM and vLLM-Omni should report `xpu`.

## Required overrides

Intel GPU runs currently need the overrides below on top of a recipe. Each
script forwards extra Hydra overrides, so append them to the command.

### Attention backend

Only the native/SDPA pair has been validated on Intel GPU. Recipes that select
FlashAttention (`_flash_3_varlen_hub` / `FLASH_ATTN_3_HUB`) need:

```bash
actor_rollout_ref.model.attn_backend=native \
actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA
```

VeOmni recipes ignore `model.attn_backend` and select actor attention through
`veomni_config.attn_implementation`, so add the eager/SDPA actor setting too:

```bash
actor_rollout_ref.actor.veomni_config.attn_implementation=eager \
actor_rollout_ref.ref.veomni_config.attn_implementation=eager
```

SDPA on Intel GPU can use FlashAttention-2 kernels (for bf16 and fp16 inputs).
FlashAttention-2 from the Kernel Hub (`kernels-community/flash-attn2`) also has an
Intel GPU build.

### Omni trainer: external modules

verl imports the modules in `VERL_USE_EXTERNAL_MODULES` before it loads the
`verl.plugins` entry points. With the default `verl_omni`, the omni trainer's
workers detect the platform before verl-hardware-plugin registers Intel GPU and
fail with `Distributed package doesn't have NCCL built in`. List the plugin
module first:

```bash
export VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin,verl_omni
```

The omni scripts keep a value that is already set and add `verl_omni` after it.
The same value works for `python -m verl_omni.trainer.main_omni`. If the trainer
attaches to a Ray cluster started earlier with `ray start`, also export it in the
shell that starts the cluster, because the workers take their environment from
it.

## Current status

Validated with the tiny-random GPU smoke tests on Arc Pro B60 and B70: FlowGRPO
(FSDP and FSDP2, rollout TP 1 and 2, rule-based and vLLM-served reward models),
DiffusionNFT, online DPO, and BAGEL FlowGRPO.

Sleep mode works on Intel GPU, so recipes run with their default sleep-mode settings.

Full-size recipes: SD3.5-Medium FlowGRPO OCR (`run_sd35_medium_ocr_lora_v1.sh`)
on 3x Arc Pro B60, with two overrides that keep it within the 24 GB cards
(smaller rollout decode batch, capped reward-model image size). Prepare the OCR
dataset and the models as in Steps 1 and 2 of the
{doc}`FlowGRPO quickstart <flowgrpo_quickstart>`, then run:

```bash
bash examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh \
    actor_rollout_ref.rollout.engine_kwargs.vllm_omni.max_num_seqs=8 \
    +reward.models.ocr.rollout.engine_kwargs.vllm.mm_processor_kwargs.max_pixels=401408
```

Reward models on Arc Pro B60: a separate reward GPU pool with async scoring, the
vLLM-served Qwen2.5-VL-3B OCR reward model, the whisper_cer HTTP scorer service
(start it with `--device xpu`), and the HPSv3, CLAP, PickScore, CLIPScore and HPSv2.1
scorers, which match their CPU scores.

FSDP2 with CPU offload on Arc Pro B60: verl's parameter and optimizer offload and FSDP2's
own `CPUOffloadPolicy` (`fsdp_config.offload_policy=True`), for FlowGRPO with LoRA and
full fine-tuning, DiffusionNFT and online DPO.

FlowGRPO with the trainer and rollout on separate GPUs, fully async
(`run_flowgrpo_qwen_image_v1_separate_async.sh`), also runs on Arc Pro B60 and
B70. Weights sync through the XCCL checkpoint engine from verl-hardware-plugin,
which registers under both `nccl` and `xccl`, so recipes keep the default
`checkpoint_engine.backend=nccl`. The smoke script pre-checks `nccl` by
importing the CUDA engine, so on Intel GPU run it with `CKPT_BACKEND=xccl`,
which selects the XCCL engine and pre-checks it instead.

Omni-modality training (`main_omni`) on Arc Pro B70, with
`VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin,verl_omni` (see
[Omni trainer: external modules](#omni-trainer-external-modules)): the
Qwen3-Omni thinker GSPO smoke tests (colocated and separate async), the
MiniCPM-o thinker GSPO smoke test and the Qwen3-Omni offline DPO smoke test.

Not yet supported on Intel GPU:

* The VeOmni engine backend.
* Qwen3-TTS GRPO with the default eager attention.

## Build Your Own Docker Image

* Intel GPU Dockerfile: [`docker/Dockerfile.xpu`](https://github.com/verl-project/verl-omni/blob/main/docker/Dockerfile.xpu)

## Example: FlowGRPO smoke test in Docker

This runs the repository's FlowGRPO smoke test with tiny random models: rollout
with vLLM-Omni, a rule-based reward plus an OCR reward served by vLLM, and two
LoRA training steps.

Inside the container from [Run](#run):

```bash
uv pip install -e ".[ocr]"
python3 tests/special_e2e/build_qwen_image_tiny_random.py --output-dir ~/models/tiny-random/Qwen-Image
hf download tiny-random/qwen3-vl --local-dir ~/models/tiny-random/qwen3-vl

NUM_GPUS=2 bash tests/special_e2e/run_flowgrpo_qwen_image.sh
```

The script prints per-step metrics and ends with
`FlowGRPO diffusion e2e test passed (training completed successfully).`
