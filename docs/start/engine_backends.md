# Optional Engine Backends

Last updated: 12/02/2026

VeRL-Omni trains the policy and reference models with FSDP — the shipped config
default is `actor.strategy: fsdp`, with `fsdp2` a selectable strategy that many
reference recipes opt into. The diffusion trainer and Qwen3-Omni Thinker can alternatively use [**VeOmni**](https://github.com/ByteDance-Seed/VeOmni). The engine is selected at the Hydra command line — see [`examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_veomni.sh`](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_veomni.sh) for a complete recipe.

## Installing VeOmni alongside vLLM

VeOmni 0.1.14's `gpu` extra pins `torch==2.11.0+cu130`, which conflicts with the `torch==2.14.0` pulled in by `vllm==0.33.0`. A plain `uv pip install veomni[gpu]==0.1.14` therefore fails dependency resolution.

Install the `veomni` extra from the `verl-omni` repository root, then add its media runtime dependencies
(CI runs the image-only VeOmni smoke and pulls `librosa`/`soundfile`/`av`/`audioread`
from the `[audio]`/`[omni]` extras; `torchcodec` is only needed when the VeOmni
engine decodes video). This is the shared CI install. For Qwen3-Omni Thinker,
install the [required kernels](#qwen3-omni-thinker-kernel-dependencies) individually
in this vLLM environment. Use a separate environment matching VeOmni's torch pin
for the full `veomni[gpu]` extra.

```bash
uv pip install -e ".[veomni]"
uv pip install torchcodec librosa soundfile av audioread
```

VeOmni 0.1.14 requires `datasets>=2.20.0,<=2.21.0`, so installing `.[veomni]`
can downgrade an existing `datasets` installation.

Verify the engine is importable:

```bash
python -c "import veomni; print('veomni', veomni.__version__)"
python -c "from veomni.distributed.offloading import load_model_to_gpu, load_optimizer, offload_model_to_cpu, offload_optimizer; print('VeOmni offloading helpers OK')"
```

The commands above check imports only. With VeOmni 0.1.14, the two-GPU Thinker
backend check and two-step V1 GSPO smoke covered forward and backward passes,
optimizer updates, expert-parallel weight export, and full-weight synchronization
to the rollout workers. Qwen-Image also passed its full-parameter engine check
and two-step LoRA FlowGRPO smoke on the same stack. These tests used tiny random
checkpoints and did not validate the full 30B Thinker checkpoint or convergence.

## Qwen3-Omni Thinker kernel dependencies

The [VeOmni GSPO launcher](../../examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_veomni.sh)
uses the following native VeOmni defaults on every training node:

| Selector | Required package |
| --- | --- |
| `flash_attention_2` | Local `flash-attn` (FA2), built for the installed torch/CUDA ABI |
| `liger_kernel` for CE, RMSNorm, SwiGLU and RoPE | `liger-kernel` |
| `fused_triton` MoE and `triton` load-balancing loss | `triton` from the installed torch stack; kernels ship in VeOmni |

`kernels` Hub attention and vLLM's internal attention package do not supply the
local `flash_attn` import used by VeOmni. The shared CI install and Docker
`veomni` target do not install local FA2; add it before using this recipe.
FA3, FA4 and Quack are not required by these defaults.

Start from the installed torch/vLLM environment and constrain its existing
packages, including torch, Triton and CUDA runtime packages, while adding the
missing dependencies:

```bash
uv pip freeze --exclude-editable > /tmp/verl-omni-thinker-constraints.txt
uv pip install -c /tmp/verl-omni-thinker-constraints.txt \
    liger-kernel ninja packaging psutil setuptools wheel
```

These constraints keep the installed torch, Triton and CUDA packages at their
current versions. If a dependency conflicts with them, uv reports a resolution error.

For FA2, use a wheel matching the installed torch, CUDA, Python and platform.
For example, a wheel built against torch 2.11 is incompatible with torch 2.14.
A source build requires a CUDA development toolkit (`nvcc`) compatible with the
installed torch build.

When building [flash-attn 2.8.3.post2](https://pypi.org/project/flash-attn/2.8.3.post2/#files)
with torch 2.14, enable C++20 for both the host compiler and `nvcc`. Run the
following commands from the unpacked source directory.

```bash
sed -i 's/-std=c++17/-std=c++20/g' setup.py
FLASH_ATTENTION_FORCE_BUILD=TRUE MAX_JOBS=4 \
    uv pip install --no-build-isolation --no-deps .
```

When the project pinned vLLM 0.30, the Thinker backend check passed on two GB200
GPUs with torch 2.13.0+cu130, locally built flash-attn 2.8.3.post1, liger-kernel
0.8.3, Triton 3.7.1 and Transformers 5.14.1. That run used normal package
initialization and a tiny random checkpoint.

On each training node, check that FA2 loads and VeOmni can resolve the Thinker operators.
VeOmni 0.1.14 no longer exports `apply_ops_config`, so this check uses `VeomniOp` to look up each implementation.

```bash
python - <<'PY'
import torch
import triton
from flash_attn import flash_attn_func, flash_attn_varlen_func
from veomni.ops import VeomniOp

VeomniOp("moe_experts", "standard", "fused_triton")
VeomniOp("gated_mlp", "standard", "liger_kernel")
print("Thinker kernels imported:", torch.__version__, torch.version.cuda, triton.__version__)
PY
python -c "import vllm_omni; import verl_omni; print('Full package imports OK')"
```

Imports do not exercise GPU execution. Before treating the stack as validated,
run both the backend check and the complete V1 smoke through normal package
initialization, as described in the [omni integration guide](../contributing/integrating_an_omni_model.md#veomni-backend-optional).
The smoke allows 1800 seconds for rollout startup because a cold FlashInfer
kernel build on GB200 can exceed vLLM-Omni's default 600-second timeout.
