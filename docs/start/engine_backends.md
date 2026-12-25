# Optional Engine Backends

Last updated: 12/25/2026

VeRL-Omni trains the policy and reference models with FSDP — the shipped config
default is `actor.strategy: fsdp`, with `fsdp2` a selectable strategy that many
reference recipes opt into. The diffusion trainer and Qwen3-Omni Thinker can alternatively use [**VeOmni**](https://github.com/ByteDance-Seed/VeOmni). The engine is selected at the Hydra command line — see [`examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_veomni.sh`](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_veomni.sh) for a complete recipe.

## VeOmni diffusion attention pairing

VeOmni and vLLM-Omni select diffusion attention independently. The shipped
vLLM-Omni rollout default is `FLASH_ATTN_3_HUB`, while an unset
`veomni_config.attn_implementation` defaults to `eager`. When selecting VeOmni
for a generic diffusion launch, set a compatible pair explicitly:

- Default FA3 rollout: set
  `actor_rollout_ref.actor.veomni_config.attn_implementation=flash_attention_3_hub`
  and
  `actor_rollout_ref.ref.veomni_config.attn_implementation=flash_attention_3_hub`.
- SDPA rollout: set
  `actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA` and set
  `actor_rollout_ref.actor.veomni_config.attn_implementation=eager` and
  `actor_rollout_ref.ref.veomni_config.attn_implementation=eager`.

The `_hub` VeOmni attention variants require the optional `kernels` package;
`eager` and local flash-attention variants do not.

## Installing VeOmni alongside vLLM

For MiniMax H3 T2VA on Ascend, see the [A5 setup and V1 launch example](install_npu.md#minimax-h3-veomni-on-a5).
The installation commands below target NVIDIA GPUs.

`vllm==0.35.0` requires `torch==2.14.0`, while `veomni[gpu]==0.1.14` requires
`torch==2.11.0+cu130`. A single `uv pip install` command cannot satisfy both
requirements. If a matching wheel is available, installing `veomni[gpu]`
separately with `uv pip install` can downgrade `torch` and leave vLLM's
dependency requirement unsatisfied.

Install the `veomni` extra from the `verl-omni` repository root, then add its media runtime dependencies
(CI runs the image-only VeOmni smoke and pulls `librosa`/`soundfile`/`av`/`audioread`
from the `[audio]`/`[omni]` extras; `torchcodec` is only needed when the VeOmni
engine decodes video). For Qwen3-Omni Thinker, install the
[required kernels](#qwen3-omni-thinker-kernel-dependencies) individually in this
vLLM environment. Use a separate environment matching VeOmni's torch pin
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

## VeOmni diffusion LoRA weight sync

With `actor_rollout_ref.actor.veomni_config.param_offload=true`, VeOmni leaves
offloaded base weights on the CPU when syncing only the LoRA adapter. This
applies once rollout has the base weights. For base exports or full-parameter
training, VeOmni still loads the model onto the GPU or NPU.

## VeOmni diffusion optimizer

The diffusion engine passes `actor_rollout_ref.actor.optim.betas`, `eps` and
`fused` to AdamW. The defaults (`[0.9, 0.95]`, `1e-8` and `true`) preserve
the previous runtime settings. Recipes that already set these fields now
use their overrides. For example, set `actor_rollout_ref.actor.optim.fused=false`
to disable fused AdamW for the actor.

## VeOmni diffusion rollout precision

`actor_rollout_ref.actor.veomni_config.model_dtype` sets the default dtype for
floating-point weights sent to rollout. Before sharding, the engine looks up
the module types returned by the base transformer's
`get_ignore_modules_in_mixed_precision()`. It exports their floating-point
weights in FP32. If the method is absent or returns no types, floating-point
parameters use `model_dtype`. This export policy leaves training precision unchanged.

If rollout needs a different selection, override
`DiffusionModelBase.veomni_export_fp32_module_names` in the model adapter.
Return exact module paths before `veomni_export_weight_keys` renames the keys.
For example, `{"dit.proj"}` selects `dit.proj.weight` and `dit.proj.bias` but
excludes `dit.proj.child.weight`. Return `set()` to disable module-level FP32 exceptions.

Full-model and LoRA base exports also preserve persistent FP32 buffers in
`state_dict`, even when the module selection is empty. Non-persistent buffers
are excluded. Adapter-only syncs omit base model buffers.

## Qwen3-Omni Thinker kernel dependencies

The [VeOmni GSPO launcher](../../examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_veomni.sh)
uses the following native VeOmni defaults on every training node:

| Selector | Required package |
| --- | --- |
| `flash_attention_2` | Local `flash-attn` (FA2), built for the installed torch/CUDA ABI |
| `liger_kernel` for CE, RMSNorm, SwiGLU and RoPE | `liger-kernel` |
| `fused_triton` MoE and `triton` load-balancing loss | `triton` from the installed torch stack; kernels ship in VeOmni |

`kernels` Hub attention and vLLM's internal attention package do not supply the
local `flash_attn` import used by VeOmni; the `fa2` extra does (see
[Flash Attention 2](install.md#flash-attention-2-omni-trainer)), and both the
shared CI install and the Docker `veomni` target include it.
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

FA2 comes from the `fa2` extra as a prebuilt wheel for this torch line:

```bash
uv pip install -c /tmp/verl-omni-thinker-constraints.txt -e ".[fa2]"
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
