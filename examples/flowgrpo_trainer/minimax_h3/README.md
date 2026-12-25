# MiniMax H3 T2VA, FL2VA, and Ref2VA FlowGRPO

Last updated: 12/21/2026

These recipes train `MiniMaxAI/MiniMax-H3` LoRA adapters with FlowGRPO for
text-to-audio-video (T2VA), first-frame image-to-audio-video (FL2VA), and
reference-to-audio-video (Ref2VA) generation. The launchers configure a
Diffusers H3 Actor and vLLM-Omni rollout for joint video and audio generation,
with CLAP and ImageBind as the default rewards. The synchronous Ascend T2VA V1
launcher also supports a native VeOmni actor.

| Platform | T2VA | FL2VA | Ref2VA |
| --- | --- | --- | --- |
| NVIDIA GPU | ✅ | ✅ | ✅ |
| Ascend NPU | ✅ | ✅ (V1 sync) | ✅ (V1 sync) |
| Cambricon MLU | ✅ | — | — |

## Install

Follow the installation guide for your platform:
[NVIDIA GPU](../../../docs/start/install.md),
[Ascend NPU](../../../docs/start/install_npu.md), or
[Cambricon MLU](../../../docs/start/install_mlu.md).

## Prepare the checkpoint

Download the complete MiniMax H3 repository rather than only one subfolder:

```bash
export MODEL_ROOT="$HOME/models/MiniMax-H3"

huggingface-cli download MiniMaxAI/MiniMax-H3 \
  --local-dir "$MODEL_ROOT"
```

The recipe uses two representations from that download:

```text
MiniMax-H3/
|-- FL2VA/             # vLLM-Omni T2VA rollout pipeline
|   `-- transformer/   # Native VeOmni T2VA Actor weights and config
|-- Ref2VA/            # vLLM-Omni Ref2VA rollout pipeline
|   `-- transformer/
|-- transformer/       # Diffusers T2VA Actor weights and config
`-- transformer_ref/   # Diffusers Ref2VA Actor weights and config
```

Set the corresponding paths before launching:

```bash
export MODEL_PATH="$MODEL_ROOT/FL2VA"
export ACTOR_CONFIG_PATH="$MODEL_ROOT/transformer"
```

The Diffusers T2VA scripts derive `ACTOR_CONFIG_PATH` as `$(dirname "$MODEL_PATH")/transformer`
when it is not set explicitly. The VeOmni T2VA actor loads weights and config
from `$MODEL_PATH/transformer` and ignores `ACTOR_CONFIG_PATH`. To override
only the config directory, append `actor_rollout_ref.model.config_path=/path/to/config`
to the launch command. Use native safetensors with bare fused keys such as
`blocks.0.attn.qkv_proj.weight`. Diffusers weights and `dit.`-prefixed training
weights use a different layout. VeOmni may initialize missing parameters
without reporting a loading error.

The Ref2VA launcher takes the repository root
as `MODEL_PATH` and resolves `Ref2VA/` and `transformer_ref/` separately. Do not
replace either official rollout transformer with a symlink to a Diffusers
transformer; rollout and Actor loading use different checkpoint layouts.

## Prepare the data

T2VA uses prompt-only data and reuses the MiniMax H3 DiffusionNFT converter.
Prepare an input directory containing either:

- `train.txt` and `test.txt`, with one prompt per line; or
- `train.jsonl` and `test.jsonl`, with a `prompt`, `text`, or `caption` field.

Convert the splits to verl-omni parquet files:

```bash
export RAW_PROMPT_DIR=/path/to/raw_prompts
export DATA_DIR="$HOME/data/vid_prompt/verl_omni"

python3 examples/diffusionnft_trainer/minimax_h3/prepare_t2va_data.py \
  --input_dir "$RAW_PROMPT_DIR" \
  --output_dir "$DATA_DIR"
```

This writes `$DATA_DIR/train.parquet` and `$DATA_DIR/test.parquet`, the paths
consumed by the T2VA launchers. Use `--train_size` or `--val_size` to create a
smaller debugging dataset.

FL2VA conditions each clip on a first frame. Reuse the DiffusionNFT FL2VA
converter (symlinked here as `prepare_fl2va_data.py`), which emits one
`<image>` token and `frame_indices=[0]`:

```bash
export RAW_FL2VA_DIR=/path/to/raw_fl2va
export FL2VA_DATA_DIR="$HOME/data/fl2va/verl_omni"

python3 examples/flowgrpo_trainer/minimax_h3/prepare_fl2va_data.py \
  --input_dir "$RAW_FL2VA_DIR" \
  --output_dir "$FL2VA_DATA_DIR" \
  --frame_mode first
```

Each `train.jsonl` / `test.jsonl` row carries a prompt and a first-frame image
path relative to the input directory; see the DiffusionNFT FL2VA recipe for the
exact schema.

For Ref2VA, create `train.jsonl` and `test.jsonl` under one input directory.
Each row accepts `images`, `videos`, and `audios`; paths may be absolute or
relative to the input directory. At least one image or video is required.
Video entries may be paths or objects with `path` and `start_time_seconds`:

```json
{"prompt":"The subject waves while the scene remains unchanged.","images":["refs/person.png"],"videos":[{"path":"refs/motion.mp4","start_time_seconds":0.0}],"audios":["refs/music.wav"]}
```

Convert both splits with:

```bash
python3 examples/flowgrpo_trainer/minimax_h3/prepare_ref2va_data.py \
  --input_dir /path/to/ref2va_jsonl_and_media \
  --output_dir "$HOME/data/minimax_h3_ref2va"
```

The official limits are at most 9 images, 3 videos, 3 standalone audios, and
12 files total. Each video/audio clip must be 2–15 seconds and total reference
media duration must not exceed 15 seconds. A standalone audio reference needs
at least one visual reference. Video soundtracks are detected and conditioned
automatically; do not list them again under `audios`.

Reference-condition rows are padded to `MAX_PROMPT_EMBEDS`, with explicit row
counts retained for Actor replay. The value must cover the largest per-sample
condition layout; multiple references at the default 2048-pixel short edge may
require a larger cap or a smaller `REF_IMAGE_SHORT_EDGE`. Generated target
trajectories remain fixed-size and never repeat reference rows across SDE steps.

## Install reward dependencies

The provided launchers enable both CLAP and ImageBind rewards.
CLAP uses `transformers` and `torchaudio`, which
are included in the standard training environment. Its default checkpoint is
downloaded from `laion/larger_clap_general` unless `CLAP_MODEL_PATH` points to
a local copy.

ImageBind is distributed separately under the
[CC BY-NC-SA 4.0 license](https://github.com/facebookresearch/ImageBind/blob/53680b02d7e37b19b124fa37bae4b6c98c38f5be/LICENSE).
From the repository root, install the H3 reward dependencies, including
the matching PyTorchVideo revision. ImageBind imports `pkg_resources`, so use `setuptools<82`.

```bash
uv pip install 'setuptools<82' \
  'git+https://github.com/facebookresearch/ImageBind.git@53680b02d7e37b19b124fa37bae4b6c98c38f5be' \
  'git+https://github.com/facebookresearch/pytorchvideo.git@6cdc929315aab1b5674b6dcf73b16ec99147735f'
```

Download `imagebind_huge.pth` and set its location:

```bash
export IMAGEBIND_MODEL_PATH=/path/to/imagebind_huge.pth
```

CLAP uses `$REWARD_DEVICE:0` in its reward worker. ImageBind runs in a
native reward worker on bundle 1 of the trainer-selected reward pool.
Its weights stay resident between steps (`reward.models.imagebind.offload=false`).
These rewards validate generated audio/video alignment but do not directly
measure fidelity to the supplied references.


## Launch

### Rollout VAE and sequence parallelism

The GPU T2VA launcher exposes `ROLLOUT_USP`/`ROLLOUT_RING` (default `1`),
`VAE_PATCH_PARALLEL_SIZE` (default `1`), `VAE_PARALLEL_MODE` (default `tile`),
and `VAE_USE_TILING` (default `False`). Encoder TP defaults to the full
`ROLLOUT_TP * ROLLOUT_USP * ROLLOUT_RING` group. Existing TP-only defaults remain
unchanged. For TP=4 with parallel VAE decode, use
`ROLLOUT_TP=4 VAE_PATCH_PARALLEL_SIZE=4 VAE_USE_TILING=True`.

Pure Ulysses uses `ROLLOUT_TP=1 ROLLOUT_USP=4 ROLLOUT_RING=1`, with
`TEXT_ENCODER_TP=4 VAE_PATCH_PARALLEL_SIZE=4 VAE_USE_TILING=True`. Local rollout
subclasses account for SP ranks without patching verl; TP remains the actual
engine TP degree. GPU acceptance for this topology on the current PR head
remains pending. H3 requires VAE mode `tile`, VAE parallel size `1` or the full
DiT group, CFG parallel size `1`, and no hybrid Ulysses x Ring. Encoder TP must
be `1` or the full DiT group and must divide 8.

Other GPU launchers can use the typed Hydra fields directly, without these
T2VA environment shortcuts. See the
[configuration reference](../../../docs/examples/config.md#rollout-sequence-and-vae-parallelism)
for GPU allocation, encoder-group validation and the small-tile VAE fallback.

### Actor FSDP sequence parallelism

The NVIDIA T2VA, FL2VA, and Ref2VA launchers accept `ACTOR_SP` (default `1`).
Set it to a divisor of the GPU count to shard each Actor's joint
text/video/audio sequence with Diffusers Ulysses context parallelism:

```bash
ACTOR_SP=2 bash examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora.sh
```

This uses the same standard equal-partition Ulysses path as Qwen-Image and
changes Actor FSDP data parallelism to `NUM_GPUS / ACTOR_SP`; it does not change
rollout `ROLLOUT_TP` or text-encoder `TEXT_ENCODER_TP`. `ACTOR_SP` must divide
the model's attention-head count (56 for the released H3 checkpoint). When a
packed layout's length is not a multiple of `ACTOR_SP`, the adapter appends
padding rows and masks them as attention keys; real rows attend exactly as
without padding and padding outputs are discarded, so arbitrary prompt and
reference lengths are supported. Use an attention backend that accepts key
masks under context parallelism (`native`, `flash_varlen_hub`, or
`_flash_3_varlen_hub`). Keep timestep staging disabled. FlowGRPO micro-batches must still share one packed layout; sequence
parallelism does not relax that replay contract.

### NVIDIA GPU

```bash
MODEL_PATH="$MODEL_ROOT/FL2VA" \
DATA_DIR="$HOME/data/vid_prompt/verl_omni" \
IMAGEBIND_MODEL_PATH=/path/to/imagebind_huge.pth \
bash examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora.sh
```

The GPU launcher uses Actor `_flash_3_varlen_hub` and rollout
`FLASH_ATTN_3_HUB`. On hardware without FA3 support, append compatible Hydra
overrides:

```bash
bash examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora.sh \
  actor_rollout_ref.model.attn_backend=native \
  actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA
```

### NVIDIA GPU (FL2VA)

```bash
MODEL_PATH="$MODEL_ROOT/FL2VA" \
DATA_DIR="$HOME/data/fl2va/verl_omni" \
IMAGEBIND_MODEL_PATH=/path/to/imagebind_huge.pth \
bash examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_fl2va_lora.sh
```

FL2VA reuses the same CPS FlowGRPO configuration as T2VA. The first-frame
condition rows are held fixed across the reverse-SDE window and re-injected
after every transition, so only the target video/audio rows are scored.

### NVIDIA GPU (Ref2VA)

```bash
MODEL_PATH="$MODEL_ROOT" \
DATA_DIR="$HOME/data/minimax_h3_ref2va" \
IMAGEBIND_MODEL_PATH=/path/to/imagebind_huge.pth \
REF_IMAGE_SHORT_EDGE=512 \
VAL_REF_IMAGE_SHORT_EDGE=1024 \
bash examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_ref2va_lora.sh
```

Ref2VA preserves the original Agent Loop token IDs and adds the official
reference presentation in rollout. Reference image/video rows use timestep
`0.999`, reference-audio rows use `1.0`, and all reference rows remain fixed
through every stochastic reverse-SDE transition. They are transported once and
reinserted by the Actor; only generated video and audio rows are stored in the
trajectory and contribute to the FlowGRPO log probability. The launcher keeps
the official reference-image short edge of 2048 by default. Set
`REF_IMAGE_SHORT_EDGE` for training and `VAL_REF_IMAGE_SHORT_EDGE` for
validation to multiples of 32 from 256 through 2048. The validation setting
defaults to the training value.

### NVIDIA GPU (V1 sync)

The V1 T2VA, FL2VA, and Ref2VA launchers use
[explicit scorer entries](../../../docs/algo/named_reward_models.md#explicit-scorer-entries).
For V1 reward overrides, use `reward.scorers.<term>.<field>` for manager settings
such as `weight` and `required`, and `reward.scorers.<term>.kwargs.<arg>` for
scorer arguments such as `reward.scorers.clap.kwargs.model_name_or_path`.
Existing commands can still pass flat `reward.reward_functions` overrides.
The V1 launchers select the legacy reward defaults when a command uses that
section. Use one reward override form per command.

The V1 recipes use TransferQueue and ReplayBuffer synchronously. They preserve
the corresponding V0 model, LoRA, reward, pipeline, and CPS FlowGRPO settings;
they select `main_diffusion_v1`, `trainer.use_v1=true`, and
`trainer.v1.trainer_mode=sync`:

```bash
# T2VA
bash examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_v1.sh

# FL2VA
bash examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_fl2va_lora_v1.sh
```

The Ref2VA V1 launcher mirrors the same sync settings on top of the V0
Ref2VA recipe (reference-image short edge, `MAX_PROMPT_EMBEDS`, and
`video_flow_shift`), with training hyperparameters aligned to the FL2VA V1
recipe:

```bash
MODEL_PATH="$MODEL_ROOT" \
DATA_DIR="$HOME/data/minimax_h3_ref2va" \
IMAGEBIND_MODEL_PATH=/path/to/imagebind_huge.pth \
REF_IMAGE_SHORT_EDGE=512 \
VAL_REF_IMAGE_SHORT_EDGE=768 \
bash examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_ref2va_lora_v1.sh
```

These recipes use the same GPU topology as their V0 counterparts. A
`separate_async` MiniMax H3 recipe is not provided: it requires dedicated
actor/rollout pools and checkpoint-engine synchronization rather than a
mechanical V1 entrypoint switch.

### Ascend NPU

```bash
MODEL_PATH="$MODEL_ROOT/FL2VA" \
DATA_DIR="$HOME/data/vid_prompt/verl_omni" \
IMAGEBIND_MODEL_PATH=/path/to/imagebind_huge.pth \
bash examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_npu.sh
```

The default FSDP2 recipe uses Actor `_native_npu`, rollout `TORCH_SDPA`, and Actor
parameter and optimizer offload. It sources the Ascend toolkit and ATB
environments from `ASCEND_HOME_PATH`, which defaults to
`/usr/local/Ascend/ascend-toolkit`.

To use VeOmni for T2VA, set `TRAIN_ENGINE=veomni` when running
`run_minimax_h3_t2va_lora_v1_npu.sh`. This synchronous V1 launcher defaults
to 16 NPUs and FSDP2. With VeOmni, it uses `eager` attention and `ACTOR_SP=1`
and targets `qkv_proj`, `out_proj`, `fc1` and `fc2` for LoRA. A pretrained
adapter must also list these names or a subset in `adapter_config.json`.
For a trusted checkpoint whose VAE loads Python code, explicitly pass
`+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.trust_remote_code=True`
as in the A5 example below.

The VeOmni actor sets `betas=[0.9, 0.999]` and `fused=false` for AdamW.
The actor and reference engines both set
`veomni_config.mixed_precision_cast_forward_inputs=false` to keep
timesteps and positions in FP32.

Follow the [six-device A5 example](../../../docs/start/install_npu.md#minimax-h3-veomni-on-a5)
to install VeOmni and run two V1 steps. The example overrides the
batch sizes for six NPUs and releases rollout memory between phases.

For two eight-device FSDP groups on a 16-NPU node, explicitly enable the
FSDP2 CPU-offload policy:

```bash
MODEL_PATH="$MODEL_ROOT/FL2VA" \
DATA_DIR=/path/to/t2va/verl_omni \
IMAGEBIND_MODEL_PATH=/path/to/imagebind_huge.pth \
NUM_GPUS=16 ROLLOUT_TP=4 TEXT_ENCODER_TP=4 \
bash examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_npu.sh \
  actor_rollout_ref.actor.fsdp_config.fsdp_size=8 \
  actor_rollout_ref.actor.fsdp_config.offload_policy=True \
  actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True
```

`fsdp_size` is the shard-group size, not the total number of devices.
This uses two replicas of eight shards; rollout TP remains four. The
existing FlowGRPO reward and SDE-window defaults are unchanged.

FL2VA and Ref2VA have V1-sync NPU launchers with the same environment
variables as their GPU counterparts and the NPU settings of the T2VA recipe:
`run_minimax_h3_fl2va_lora_v1_npu.sh` and
`run_minimax_h3_ref2va_lora_v1_npu.sh`. Both default to 16 NPUs with
`ROLLOUT_TP=4`. On Atlas A5, 8 NPUs with `ROLLOUT_TP=2` are enough: set
`NUM_GPUS=8 ROLLOUT_TP=2` for the FL2VA launcher and `N_GPUS=8 ROLLOUT_TP=2`
for the Ref2VA launcher, which reads a different variable.

### Cambricon MLU

```bash
MODEL_PATH="$MODEL_ROOT/FL2VA" \
DATA_DIR="$HOME/data/vid_prompt/verl_omni" \
IMAGEBIND_MODEL_PATH=/path/to/imagebind_huge.pth \
bash examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_v1_mlu.sh
```

The MLU V1 launcher uses the synchronous TransferQueue trainer with FSDP2 on
one node with eight MLU devices. It uses Actor `native`, rollout `TORCH_SDPA`,
and Actor parameter offload. For the V0 trainer, use `run_minimax_h3_t2va_lora_mlu.sh` with the same
environment variables.

The launchers default to online W&B logging, except the Ref2VA launchers
(`run_minimax_h3_ref2va_lora.sh` and `run_minimax_h3_ref2va_lora_v1_npu.sh`),
which default to offline. Set `WANDB_MODE` to override either. Checkpoints and
logs are written under
`outputs/<launcher-name>/` unless `OUTPUT_DIR` is set.

## Default configuration

| Setting | Default |
| --- | --- |
| Devices | 8 GPU / 16 NPU / 8 MLU |
| Rollout DiT TP | 2 GPU / 4 NPU / 2 MLU |
| Text-encoder TP | Same as rollout TP with SP disabled |
| Training batch size | 32 |
| PPO mini-batch / per-device micro-batch | 16 / 1 |
| Rollouts per prompt | 8 |
| LoRA rank / alpha | 64 / 128 |
| Learning rate | `3e-4` |
| Training output | `256x384`, 121 frames at 24 FPS |
| Validation output | `512x768`, 121 frames at 24 FPS, 40 inference steps |
| Rollout inference steps | 10 |
| CPS window | 3 contiguous transitions from `[0, 8)` |
| Total training steps | 100 |

The Ref2VA launcher defaults to rollout/text-encoder TP 4, `448x288`, 96
requested frames, 10 inference steps, `MAX_PROMPT_EMBEDS=12288`, rollout n=8,
and Actor micro-batch 1. It enables layerwise rollout offload and FSDP2 Actor
parameter/optimizer offload because reference presentations can be much longer
than T2VA prompts.

Without sequence parallelism, `NUM_GPUS` must be divisible by `ROLLOUT_TP`
and `TEXT_ENCODER_TP` defaults to `ROLLOUT_TP`. The GPU T2VA launcher includes
sequence parallelism in that default: `ROLLOUT_TP * ROLLOUT_USP * ROLLOUT_RING`.
`TEXT_ENCODER_TP` is forwarded as `actor_rollout_ref.rollout.text_encoder_tp_size`
(without `+`), using the same diffusion engine path as NFT. With the pinned
backend, ETP must be `1` or the complete DiT group size
`ROLLOUT_TP * ROLLOUT_USP * ROLLOUT_RING`, and must divide 8 for H3.
For example, `ROLLOUT_TP=1 ROLLOUT_USP=4 ROLLOUT_RING=1 TEXT_ENCODER_TP=4`
shards the encoder across all four DiT ranks. Without SP,
`ROLLOUT_TP=4 TEXT_ENCODER_TP=4` also uses four ranks; `TEXT_ENCODER_TP=1`
disables encoder sharding. ETP is independent of CPU/layerwise offload.
The V1 sync and NPU launchers retain their TP-only environment defaults.

The legacy `+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.text_encoder_tp_size`
override remains supported; conflicting values fail at startup. The fix for
[#563](https://github.com/verl-project/verl-omni/issues/563) preserves ETP through
CLI conversion into the fused diffusion engine's parallel config.

The recipe uses an Actor micro-batch of 1 because samples with different packed
video/audio/text layouts cannot share one H3 forward. A larger micro-batch is
valid only when every sample has the same packed layout.

MiniMax H3 requires a named `ASPECT_RATIO`, one of `21:9`, `16:9`, `4:3`,
`1:1`, `3:4`, or `9:16`. The explicit height and width select the generated
canvas and must be multiples of 32; the provided launchers use `256x384` with
`ASPECT_RATIO=16:9`.

Common environment overrides are:

| Variable | Purpose |
| --- | --- |
| `WORKSPACE` | Base directory for default model and data paths |
| `TRAIN_ENGINE` | Ascend T2VA synchronous V1 actor backend, `fsdp2` (default) or `veomni` |
| `ACTOR_SP` | Actor sequence parallelism in the Ascend T2VA V1 launcher. VeOmni requires `1` |
| `MODEL_PATH` | Official `MiniMax-H3/FL2VA` rollout pipeline |
| `ACTOR_CONFIG_PATH` | Diffusers Actor weights and config directory. Ignored by VeOmni. |
| `DATA_DIR` | Directory containing `train.parquet` and `test.parquet` |
| `OUTPUT_DIR` | Checkpoint and log root |
| `NUM_GPUS` | Devices per node |
| `ROLLOUT_TP` | vLLM-Omni DiT tensor parallel size |
| `TEXT_ENCODER_TP` | H3 text-encoder tensor parallel size |
| `MAX_PROMPT_EMBEDS` | Prompt/reference-row padding cap; defaults to 12288 |
| `REF_IMAGE_SHORT_EDGE` | Ref2VA training image short edge; defaults to 2048 |
| `VAL_REF_IMAGE_SHORT_EDGE` | Ref2VA validation image short edge; defaults to the training value |
| `REWARD_NUM_WORKERS` | Number of reward workers |
| `REWARD_DEVICE` | Reward device type, such as `cuda`, `npu`, or `mlu` |
| `CLAP_MODEL_PATH` | CLAP model ID or local path |
| `IMAGEBIND_MODEL_PATH` | Local ImageBind checkpoint path |
| `ASPECT_RATIO` | Named H3 canvas ratio |
| `HEIGHT` | Training output height |
| `WIDTH` | Training output width |
| `NUM_FRAMES` | Training and validation frame count |
| `INFER_STEPS` | Training rollout inference steps |
| `VAL_HEIGHT` | Validation output height |
| `VAL_WIDTH` | Validation output width |
| `TOTAL_TRAINING_STEPS` | Number of trainer steps |

Extra Hydra overrides may be appended to either launcher command.

## Current limitations

- The TransferQueue-specific Agent Loop path does not yet support variable
  reference-row padding; the default diffusion Agent Loop manager does.
- Distilled checkpoint-specific sigma schedules are rejected because Actor and
  rollout replay currently use the standard H3 video/audio schedules.
- CLAP and ImageBind are required by the provided launchers; change the reward
  configuration explicitly if either reward is unavailable.
