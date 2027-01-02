# Offline diffusion model publishing

Last updated: 12/31/2026

`verl_omni.model_merger` converts an existing FSDP actor checkpoint into a local
transformer or self-contained inference pipeline. It follows verl's
`ModelMergerConfig`, `merge_and_save()` and `cleanup()` lifecycle without routing
diffusion configs through Transformers `AutoConfig`. The CLI entrypoint only
parses and dispatches operations; shared arguments and configuration live in
`base_model_merger.py`. One `FSDPModelMerger` in `fsdp_model_merger.py` owns
publication and selects an `ExportPlan` per architecture: `fsdp_checkpoint.py`
reads rank checkpoints, `diffusers_contract.py` validates the Diffusers base, and
`models/` holds each architecture published in a native layout
(`models/minimax_h3.py` and `models/magi2.py`).

## Supported architectures

The FSDP exporter supports the following layouts.

| Architecture | Canonical transformer | `transformer` output | `pipeline` output |
| --- | --- | --- | --- |
| Qwen-Image | QwenImageTransformer2DModel | Yes | Yes |
| Qwen-Image-Edit Plus | QwenImageTransformer2DModel | Yes | Yes, including processor |
| SD3 / SD3.5 | SD3Transformer2DModel | Yes | Yes, including all three text encoders/tokenizers |
| Flux | FluxTransformer2DModel | Yes | Yes |
| Wan / Wan2.2 | WanTransformer3DModel | Yes | Yes, preserving an optional base `transformer_2` |
| LTX-2 | LTX2VideoTransformer3DModel | Yes | Yes, including audio VAE, connectors and vocoder |
| MiniMax H3 | MiniMaxH3Transformer3DModel | Yes | Yes, converted to the native fused H3 package |
| MAGI-2 482B | Magi2ForTraining | Native indexed DiT with fused LoRA | Native base and frozen audio, video and text assets |
| Boogu-Image | BooguImageTransformer2DModel (`boogu-image`) | Yes | Yes, through the canonical external pipeline |

For Diffusers models, `--output_format transformer` writes a component loadable
with its canonical class's `from_pretrained()`. MAGI-2 uses the
[native indexed layout](#magi-2-native-teacher). The default
`--output_format pipeline` replaces the trained transformer and preserves the
other base components. Full-state checkpoints must supply every actor parameter.

For standalone MiniMax H3 output, the base is the canonical Diffusers actor
transformer. For complete Pipeline output, the base is a native MiniMax H3
package: the exporter converts Diffusers names and QKV/GEGLU layouts to the
fused `MiniMaxH3DiTModel` schema, synthesizes and checks `rope.inv_freq`, and
preserves the remaining native audio/video/text components. Boogu resolves the
installed canonical external classes. Both native H3 releases and some Boogu
releases carry Python assets, so copying those local assets requires
`--trust-remote-code`.

BAGEL is deliberately excluded: its training class derives from
`NonDiffusersModelBase` and needs a different native publishing contract.
MiniMax-H3-Image (`MiniMaxH3ImagePipeline`) is also excluded from complete
pipeline publishing here because its native PDD release uses an audio-free
`MiniMaxH3DiTModel` plus `pdd_fused_heads.safetensors` / `MiniMaxH3ImageVAE`
(handled by `verl_omni.pipelines.minimax_h3_image_diffusion_nft.checkpoint`);
LoRA-only adapter export (`save_lora_only=True`) and standalone
`MiniMaxH3Transformer3DModel` publishing remain supported.

Supported checkpoint representations:

- One-dimensional FSDP2 DTensor `Shard(d)` and `Replicate`, including uneven and
  empty shards. All mesh coordinates, shapes, placements and dtypes are checked.
- Ordinary full tensors in a one-rank checkpoint.
- Ordinary full-shaped tensors in a multi-rank checkpoint only when every replica
  is exactly equal. Plain dim-0 shards are not guessed or concatenated.

LoRA checkpoints can export an adapter or fuse it into complete model weights;
see [LoRA checkpoints](#lora-checkpoints). Not supported yet: FSDP1 `ShardedTensor`,
HSDP/FSDP+TP, quantized weights, unaudited custom pipelines, architectures
outside the audited table, BAGEL and Omni publishing. Standard Transformers can
continue using `python -m verl.model_merger`; delegation through this entrypoint
is a follow-up. A training engine named `diffusers` does not establish that its
custom model uses a Diffusers publishing layout.

## Inputs

Prepare three non-overlapping local directories: the saved actor, the compatible
base pipeline (or standalone transformer for component output), and an **absent**
output directory whose parent already exists.

```text
actor/
  fsdp_config.json
  lora_train_meta.json  # LoRA checkpoints only
  model_world_size_2_rank_0.pt
  model_world_size_2_rank_1.pt
  huggingface/config.json

base/
  model_index.json
  transformer/config.json
  transformer/diffusion_pytorch_model.safetensors[.index.json]
  # Native MiniMax H3 instead uses model.safetensors[.index.json].
  vae/...
  text_encoder/...
  tokenizer/...
  scheduler/...
```

The transformer config saved during training must agree with the base's
behavior-affecting config. The exporter constructs a tiny-memory meta-device
schema and checks exact trained keys and shapes. The base must contain standard
safetensors files/indexes. Frozen assets are copied, not downloaded. Hub-cache
file symlinks are dereferenced into regular output files and directory symlinks
are rejected. Python assets are rejected unless `--trust-remote-code` is set;
this is required for local native MiniMax H3 and custom Boogu releases. Component
export reads only the selected config and safetensors, omitting unused assets.

Only trusted checkpoint files may be opened: torch checkpoint deserialization is
pickle-based. `--trust-checkpoint` explicitly acknowledges this; it is **not a
sandbox**. Do not modify source/base files while exporting. Source fingerprints
are checked again before publication.

## CLI and Python

```bash
python -m verl_omni.model_merger merge \
  --backend fsdp \
  --local_dir "$ACTOR_CHECKPOINT" \
  --target_dir "$OUTPUT" \
  --base_model "$BASE_PIPELINE" \
  --trust-checkpoint

python -m verl_omni.model_merger test \
  --backend fsdp \
  --test_hf_dir "$OUTPUT"
```

For a standalone Diffusers component:

```bash
python -m verl_omni.model_merger merge \
  --backend fsdp \
  --local_dir "$ACTOR_CHECKPOINT" \
  --target_dir "$OUTPUT" \
  --base_model "$DIFFUSERS_TRANSFORMER" \
  --output_format transformer \
  --trust-checkpoint
```

Component output may also select a component from a full base pipeline. The
output contains `config.json`, standard Diffusers safetensors and the manifest,
not a misleading `model_index.json`.

Architecture selection is automatic and fail-closed. Complete pipelines use
`model_index.json['_class_name']`; standalone components use
`config.json['_class_name']`. The actor config must match the selected canonical
training class. Qwen-Image and Qwen-Image-Edit share one standalone transformer,
so their component artifacts need no synthetic parent-pipeline choice.

Wan pipelines always treat the actor checkpoint as the repository-standard
`transformer` training component. A base `transformer_2` and the
`boundary_ratio` / `expand_timesteps` options are copied unchanged, so a dual-Wan
output contains both transformers without a Wan-specific CLI choice. Publishing
a separately trained `transformer_2` will require authoritative component
metadata in the checkpoint; one actor checkpoint is never duplicated into both
slots.

For a complete native MiniMax H3 package, point `--base_model` at the
T2VA/FL2VA/Ref2VA pipeline directory and explicitly trust its local component
code:

```bash
python -m verl_omni.model_merger merge \
  --backend fsdp \
  --local_dir "$ACTOR_CHECKPOINT" \
  --target_dir "$OUTPUT" \
  --base_model "$MINIMAX_H3_PIPELINE" \
  --trust-checkpoint \
  --trust-remote-code
```

The CLI does not expose an algorithm choice. FlowGRPO, NFT and distribution
matching use the same publisher when they save the same complete transformer.

```python
from verl_omni.model_merger import ModelMergerConfig, merge_model, validate_artifact

result = merge_model(ModelMergerConfig(
    operation="merge",
    backend="fsdp",
    local_dir=checkpoint_dir,
    target_dir=output_dir,
    base_model=base_pipeline_dir,
    trust_checkpoint=True,
))
validate_artifact(result.output_dir)
```

The actor configuration defaults to `<local_dir>/huggingface`; use
`--hf_model_config_path` to select another local Hugging Face config directory.
`--hf_upload_path ORG/REPO` uploads a successfully published artifact, and
`--private` requests a private repository. Upload happens only after local
publication and validation; an upload failure does not delete the local artifact.

The default dtype is **preserve**. `--dtype float32`, `float16` or `bfloat16`
explicitly casts checkpoint-derived floating tensors, except declared fp32
islands. Integer/bool buffers and copied frozen base weights are never cast.
Non-finite source values and overflow during casting fail export.

`--max_shard_size` is an output safetensors accumulation budget **in bytes**
(default 2 GiB). An individual larger tensor gets its own shard. Rank archives
are mmap-loaded on CPU and tensors are reconstructed one at a time; this avoids
retaining a complete merged transformer, but it is **not a hard RSS limit**.
Mapped-page residency, reconstruction, serializer/verification copies and source
metadata consume additional memory. MiniMax H3 QKV conversion temporarily holds
three source projections plus the fused output tensor. No fallback to eager
loading is performed for unsupported serialization.

## LoRA checkpoints

By default, the `merge` command detects LoRA weights and writes
`lora_adapter/adapter_config.json` and `lora_adapter/adapter_model.safetensors`.
Full checkpoints also export the base model in the selected `pipeline` or
`transformer` layout, without fusing LoRA into its weights. LoRA-only checkpoints
export just the adapter; `--base_model` identifies the original model and does
not need to be available locally. To verify the adapter files, run the `test`
command with `--test_hf_dir "$OUTPUT/lora_adapter"`.

Omni actors (for example a Qwen3-Omni thinker trained with `omni_trainer`) can
also save LoRA-only checkpoints with
`actor_rollout_ref.actor.checkpoint.save_lora_only=true`. When the actor's
`huggingface/config.json` is a transformers config, the adapter is exported with
`task_type: CAUSAL_LM` so it loads with `PeftModel.from_pretrained` on the
original model. Diffusion adapters keep `task_type: null`. `--fuse-lora` and full
model export remain diffusers-only.

Pass `--fuse-lora` to publish a complete model instead. The selected adapter is
folded into its base weights as `W + (lora_alpha / r) * B @ A`, computed in fp32
and cast back to the base weight dtype before the `--dtype` policy. The sum is
rounded once. PEFT `merge()` on CPU instead rounds the update to the adapter
dtype before adding it, so bf16/fp16 adapters (for example trained with
`lora_dtype`) can differ by about one ulp of the largest weight; fp32 adapters
match exactly. The output layouts, verification and loaders are the same as for
full training; no PEFT/LoRA support is needed to load the fused model.

```bash
python -m verl_omni.model_merger merge \
  --backend fsdp \
  --local_dir "$LORA_ACTOR_CHECKPOINT" \
  --target_dir "$OUTPUT" \
  --base_model "$BASE_PIPELINE" \
  --adapter-name default \
  --fuse-lora \
  --trust-checkpoint
```

Fusion accepts two checkpoint layouts and requires a locally available `--base_model`:

- **Full state** (default save): `*.base_layer.*` base tensors, adapter tensors and
  all other transformer tensors. Base weights come from the checkpoint and the
  renamed tensor set must match the transformer schema exactly.
- **LoRA-only** (`checkpoint.save_lora_only=True`): only adapter tensors. Every
  base tensor is read from `--base_model`, which must therefore be the base used
  for training. This layout is valid only when adapter initialization leaves
  the base weights unchanged, as with default `gaussian` (`lora_init_weights`)
  and PEFT's `true`/`false`. PEFT's `pissa` (including `pissa_niter_*`), `olora`,
  `corda` and `loftq` rewrite the base weights before training, and
  `save_lora_only` drops the rewritten weights. `lora_train_meta.json` does not
  record the initialization, so the merger cannot detect this and fusing onto the
  original base publishes the wrong model; use the full-state layout for those
  initializations, and check any other initialization against PEFT first. A native
  MiniMax H3 pipeline base uses the fused native layout and is rejected here;
  export the standalone transformer from a Diffusers H3 base.

`--adapter-name` (default `default`) selects exactly one adapter. Other adapters,
such as DiffusionNFT's `old`, are not fused and are listed in the manifest's
`lora_fusion.excluded_adapters`. `lora_train_meta.json` records the `default`
adapter's positive integer `r` and `lora_alpha`; every adapter created by
verl-omni training shares them. A/B pairing, shapes and rank are validated for
all adapters, including excluded ones.

Only linear LoRA A/B weights are supported. Export fails for missing or invalid
metadata, unpaired A/B tensors, rank or shape mismatches, non-linear targets,
DoRA magnitude, LoRA bias or embedding tensors, a missing adapter, and partial or
mixed tensor sets. rsLoRA and PEFT `alpha_pattern` are not recorded in the
metadata and cannot be detected: verl-omni training never enables them, but an
external `lora_adapter_path` that used them would be fused with the wrong scale.

The manifest `lora_fusion` record lists the adapter, `r`, `lora_alpha`, scaling,
base-weight source, fused modules and excluded adapters, and the source
fingerprint includes `lora_train_meta.json`. For VeOmni LoRA checkpoints, only
adapter export from a LoRA-only save is
supported. See [RFC #675](https://github.com/verl-project/verl-omni/issues/675).
For adapter export, rank and alpha come from `lora_train_meta.json`, target
modules are inferred from the weights, and named adapters must share the saved
configuration. RS-LoRA and per-layer rank/alpha patterns are not supported. The
VeOmni diffusion engine refuses to start from an adapter that uses them, trains
biases or has a fractional `lora_alpha`.

The exported `adapter_config.json` does not record `exclude_modules`. The adapter
gives the same output, but further training from it also trains the excluded
layers unless you add `exclude_modules` back to that file. A MiniMax H3 adapter
trained with VeOmni keeps VeOmni's module names (`dit.blocks.0.attn.qkv_proj`,
`mlp.fc1`), so only VeOmni can load it, not Diffusers or vLLM-Omni.

## MAGI-2 native teacher

Select the exact adapter evaluated for handoff. The example assumes the
evaluated policy was `old`. Use `--adapter-name default` for the online actor.

```bash
python -m verl_omni.model_merger merge --backend fsdp \
  --local_dir "$STEP/actor" --trust-checkpoint \
  --base_model "$MAGI_ROOT/base" --target_dir "$OUT/teacher" \
  --output_format transformer --fuse-lora --adapter-name old --dtype preserve

python -m verl_omni.model_merger test --backend fsdp --test_hf_dir "$OUT/teacher"
```

Use a trusted LoRA-only FSDP2 checkpoint with the actor's `arch_config` and
`base_identity` in `huggingface/config.json`. The native base needs the matching
`config.json`, `model.safetensors.index.json` and all indexed shards. Keep the
pinned Hub snapshot or download metadata. For an offline copy, record the
original verified 40-character Hub commit in `base/revision.txt`. The revision
and the SHA256 of the original index must both match the actor.

The merger reconstructs 88 pairs of LoRA factors and computes each update in
FP32 before rounding to the original projection dtype. It preserves the other
768 tensors, including all routed experts, and always writes a new safetensors
index. The original revision is recorded in the manifest only. Allow at least
965 GB of additional disk for the DiT and room for the index, filesystem
overhead and any copied assets. A single unsplit expert tensor can be 16 GiB
even with a smaller `--max-shard-size`.

For a complete native vLLM-Omni tree, set `--base_model "$MAGI_ROOT"` and
`--output_format pipeline`. Supply the released `base/audio_latent_stats.safetensors`,
`text_encoder/`, `turbo_vae/`, `vae/Wan2.2_VAE.pth` and
`ear_vae/pretrained_weight/ear_vae_44k.pyt`. This puts the merged DiT under
`base/`. Check the selected adapter and input fingerprints in
`merge_manifest.json`, then reload the teacher without LoRA in a fresh process
and compare the 16-step audio and video outputs against the evaluated policy
before handing it off.

## Verification and failure semantics

Before publication the exporter:

1. Verifies pipeline components, transformer configs, base headers and exact
   trained tensor coverage.
2. Reconstructs DTensors and checks their slices against the original shards;
   replica copies must agree exactly.
3. Reopens every written safetensors shard and checks exact post-cast values,
   shapes and dtypes against its intended tensors.
4. Checks unchanged copied assets, input immutability, output indexes and SHA256
   inventories.

The portable `merge_manifest.json` records the selected architecture, source/base
fingerprints, output tensor/file inventories, dtype and verification outcomes.
Known location-only config metadata (`_name_or_path`, `name_or_path`) is removed
with a recorded deterministic transform. No source directory is recorded in the
manifest. SHA256 validates consistency, not publisher authenticity.

The verl-style `test --test_hf_dir` operation checks published files, checksums,
tensor metadata and indexes without loading source rank checkpoints. The Python
helper remains named `validate_artifact()` because that is its precise action.
It does not rerun training or certify
past source round-trip claims if the artifact and manifest are both replaced.

Publication uses an exclusive lock and owned sibling staging. Linux
`renameat2(RENAME_NOREPLACE)` prevents replacing even an empty directory created
concurrently. Other platforms fail explicitly. Errors clean only this export's
staging/lock, never the source or another exporter's files. Existing targets are
not overwritten; automatic crash recovery/resume is not implemented.

Runtime validation is recorded as `not_run`: there is no implicit generation or
GPU use during export. A two-rank CPU/Gloo integration test trains every available
tiny transformer for one real forward/backward/AdamW step under FSDP2, saves it
through `FSDPCheckpointManager`, merges the resulting rank-local DTensors, reloads
the published component or pipeline, and matches the trained actor's fixed-input
forward output. The MiniMax H3 case additionally loads every converted tensor
through the native vLLM-Omni `MiniMaxH3DiTModel.load_weights()` path.

CPU tests also exercise standalone genuine DTensor serialization, fresh-process
CLI export, tiny complete pipeline reload and transformer-forward parity across
the eight architecture identities above.
All eight also have dtype/fp32-island and incomplete-state checks. Seven
Diffusers-compatible pipelines exercise their canonical complete
`from_pretrained()` loader; MiniMax H3 exercises exact native schema coverage,
QKV interleaving, GEGLU reordering, rope synthesis, copied-component integrity,
and both single-rank and real two-rank DTensor conversion. Wan additionally
covers preservation of its second transformer and scalar options. A registry coverage test
fails if a new Diffusers training architecture is added without exporter coverage.

Run the matrix with the project's venv and optional `boogu-image` dependency:

```bash
TORCH_COMPILE_DISABLE=1 TORCHINDUCTOR_DISABLE=1 OMP_NUM_THREADS=1 \
  python -m pytest tests/model_merger/test_architectures_on_cpu.py \
  tests/model_merger/test_lora_fusion_on_cpu.py -v
```

The LoRA tests cover all eight architectures with full-state and LoRA-only
checkpoints, both single-rank and two-rank DTensors. They compare fused tensors
with PEFT's own `merge()`, reload without adapter layers, check fixed-input
forward parity and exercise the dtype/fp32-island policy. Pipeline tests cover
both layouts for all seven Diffusers-compatible pipelines and verify copied
frozen components, including Wan's second transformer. MiniMax H3 tests check
full-state native conversion and rejection of LoRA-only native pipeline export.

Each architecture also trains `default` with a frozen `old` adapter for one
two-rank FSDP2 step, saves both layouts through `FSDPCheckpointManager`, and
checks the published model against the trained LoRA actor's forward output.
The H3 LoRA case additionally checks the native DiT loader. Optional Boogu cases
are reported explicitly as skipped when its package is unavailable.

Without `boogu-image`, only its cases are skipped; this is not evidence that Boogu
was tested. Historical validation environment (Diffusers 0.40.0; recorded before
the project raised its minimum to 0.43.0). Local verification used Diffusers 0.40.0
and canonical Boogu source revision `25f8f888298224a94e5ec2abafb98abea9031a0d` on
PYTHONPATH, without changing the shared venv. Boogu's declared dependency ranges
differ from that venv; source execution is not dependency-resolver or clean-install
validation.

These tests use random tiny weights on CPU; they are not real-weight/GPU or
production image-quality evidence. Real checkpoint save/export/load remains a
release acceptance gate.

For a manual loader check after export:

```python
from diffusers import QwenImagePipeline

pipeline = QwenImagePipeline.from_pretrained(output_dir, local_files_only=True)
```

See [RFC #596](https://github.com/verl-project/verl-omni/issues/596) for the
subsequent LoRA, Transformers reuse, BAGEL and stage-specific work packages.
