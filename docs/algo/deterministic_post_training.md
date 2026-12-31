# Deterministic Post-Training

Last updated: 12/31/2026.

By default, verl-omni RL training is **not bitwise reproducible**: identical configs run twice can produce different reward curves due to nondeterminism in GPU kernels, batch composition, request routing, and sampling. This page documents the effort to make post-training deterministic across multiple aspects (reward inference, actor-rollout generation, diffusion sampling, and eventually end-to-end bitwise-aligned reward curves).

**Supported: reward inference determinism** (VLM reward-model / GRM scoring), **actor-rollout generation determinism** (vLLM-Omni server + worker subprocess determinism and pre-`ray.init()` env propagation; serial `max_num_seqs=1` for diffusion), **seeded diffusion-sampling determinism** for the V1 `sync` trainer (SD3.5-Medium LoRA fixture; boundary below), and a **unified determinism configuration/seed policy**. The unified policy derives component flags and seeds but does not by itself guarantee end-to-end bitwise reproducibility. The remaining aspects are tracked as future work — see [Scope](#scope).

## Scope

| Component | Status |
|---|---|
| GRM inference — floating-point determinism | ✅ Supported |
| GRM inference — batch invariance (`VLLM_BATCH_INVARIANT`) | ✅ Supported |
| GRM inference — deterministic multi-replica routing (`NaiveRouter` crc32) | ✅ Supported |
| GRM inference — per-request sampling seed | ✅ Supported |
| Actor-rollout generation determinism (worker subprocess + env propagation; serial `max_num_seqs=1` for diffusion) | ✅ Supported |
| Unified determinism config and seed policy | ✅ Supported |
| Diffusion sampling determinism — V1 `sync`, seeded SDE windows | ✅ Supported |
| Strict PyTorch algorithms during diffusion FSDP actor updates | Opt-in |
| End-to-end bitwise-aligned reward curves | 🚧 Future |

For the upstream full-determinism feature (actor rollout, FSDP/Megatron, trainer backend), see verl's [`docs/advance/determinism.md`](https://github.com/verl-project/verl/blob/main/docs/advance/determinism.md). verl-omni adopts those layers incrementally. `trainer.determinism` is the single user-facing entrypoint for the supported configuration and seed policy; per-component `full_determinism` flags remain available for component-local runs.

## When to use

- **Debugging** — reproduce a reward-score anomaly exactly.
- **Regression testing** — verify a code change has no silent effect on GRM scores.
- **Research** — fair comparison of reward-side algorithmic changes.

Leave determinism off for production training — deterministic kernels are slower, cuDNN benchmarking is disabled, and batch invariance can serialize.

## Enable

### Unified policy

Enable the unified policy and provide its master seed:

```yaml
trainer:
  determinism:
    enable: true
    seed: 42
```

Or via Hydra overrides:

```bash
python -m verl_omni.trainer.main_diffusion_v1 \
  trainer.determinism.enable=true \
  trainer.determinism.seed=42 \
  [other config overrides...]
```

The same block is available to `main_diffusion` and `main_omni`. Megatron engine configs expose the block but reject `enable=true`; use FSDP or VeOmni. Before `ray.init()`, the policy:

- sets `actor_rollout_ref.rollout.full_determinism=true` and derives rollout, diffusion validation-rollout, and diffusion SDE-window seeds; Omni validation keeps its schema-compatible rollout seeding rather than adding an unsupported `val_kwargs.seed`;
- enables `full_determinism` on configured actor/ref FSDP or VeOmni engine blocks and derives their seeds; non-diffusion FSDP blocks also get `batch_invariant=true`, which the upstream Omni FSDP engine consumes, while VeOmni and the diffusion-local FSDP engine keep their existing backend behavior;
- enables the legacy reward rollout and each named engine reward rollout, deriving their seeds;
- seeds `data.seed` and `actor.data_loader_seed`, and passes seeded generators to the diffusion train/validation loaders.

The entrypoints then run the existing component-level export chain: `export_full_determinism_env` publishes `VERL_FULL_DETERMINISM=1` and `PYTHONHASHSEED=<seed>`, and `export_batch_invariant_env` publishes the upstream `BATCH_INVARIANT_ENV` settings when a configured FSDP engine requests `batch_invariant`.

`trainer.determinism.seed` is required when the policy is enabled and must be in `[0, 2**32)` because the downstream determinism hook also seeds NumPy. A component seed may equal the master seed or retain its documented default (`42`, or `null` for data/window/validation seeds); a different non-default value is rejected as a conflict. The unified policy takes precedence over component `full_determinism` booleans. When it is disabled, component-level settings and environment behavior are unchanged.

Policy-owned values in `ray_init.runtime_env.env_vars` must be present and match the unified policy. A conflicting value such as `VERL_FULL_DETERMINISM=0` or a different `PYTHONHASHSEED` is rejected before `ray.init()`, as is an `env_vars=null` override that drops an exported value; unrelated settings such as `OMP_NUM_THREADS` are preserved. The trainer entrypoint must also initialize Ray itself: if Ray is already initialized, enabling the policy fails before any remote work because an existing cluster cannot receive the policy runtime environment.

This policy configures the supported determinism layers; it does not by itself guarantee bitwise equality across request-completion order, distributed reductions, gradient accumulation, checkpoint resume, or async scheduling. End-to-end bitwise reward curves remain future work.

### Strict PyTorch algorithms for diffusion FSDP actor updates

With the unified policy enabled, verl requests deterministic algorithms in warning mode. PyTorch's native Flash Attention backward can still produce different query gradients for identical inputs. This can change the actor's parameter update.

To require deterministic PyTorch algorithms during diffusion FSDP or FSDP2 actor updates, add these overrides to your training command.

```bash
trainer.determinism.enable=true \
trainer.determinism.seed=42 \
trainer.determinism.strict_actor=true
```

`strict_actor` defaults to `false` and requires the unified policy and a valid seed. The worker applies strict mode to all training mini-batches in the update, including backward and optimizer steps. PyTorch raises if it detects an operation without a deterministic implementation. The worker restores both PyTorch settings even if the update fails.

The setting is process-wide during the update. Use it only when the worker runs updates serially without concurrent work. Deterministic kernels can take more time and memory. Custom kernels outside PyTorch's checks and end-to-end reproducibility remain outside this guarantee.

### Reward inference determinism

Set `reward.reward_model.rollout.full_determinism=true` and a `seed` under the `reward_model.rollout` block:

```yaml
reward:
  reward_model:
    enable: true
    rollout:
      name: vllm_omni
      full_determinism: true
      seed: 42
```

Or via Hydra overrides:

```bash
python -m verl_omni.trainer.main_diffusion_v1 \
  reward.reward_model.enable=true \
  reward.reward_model.rollout.full_determinism=true \
  reward.reward_model.rollout.seed=42 \
  [other config overrides...]
```

### Actor-rollout generation determinism

Set `actor_rollout_ref.rollout.full_determinism=true` and a fixed `actor_rollout_ref.rollout.seed`. For diffusion rollouts, also serialize per-replica execution (`max_num_seqs=1`, `step_execution=false`) until vLLM-Omni supports batch-invariant packed diffusion execution:

```bash
python -m verl_omni.trainer.main_diffusion_v1 \
  actor_rollout_ref.rollout.name=vllm_omni \
  actor_rollout_ref.rollout.full_determinism=true \
  actor_rollout_ref.rollout.seed=42 \
  actor_rollout_ref.rollout.max_num_seqs=1 \
  actor_rollout_ref.rollout.step_execution=false \
  [other config overrides...]
```

Sampling params (`temperature`, `top_k`, `top_p`) remain user-configured under `reward.reward_model.rollout`; the flag does not override them. Greedy decoding uses `temperature=0`; controlled pseudorandom sampling uses `temperature>0` plus the per-request `seed`. When `temperature` or `top_p` is tuned away from the upstream rollout defaults (`1.0`), both are forwarded with the request, and a non-default `top_k` is forwarded when set; otherwise the scorer's own tuned defaults (e.g. genrm_ocr's `temperature=0.7`, `top_p=0.8`) apply.

## Configuration Reference

| Parameter | Default | Description |
|---|---|---|
| `trainer.determinism.enable` | `false` | Enables the unified component flag and seed policy |
| `trainer.determinism.seed` | `null` | Master seed; required when the unified policy is enabled |
| `actor_rollout_ref.rollout.full_determinism` | `false` | Enables actor-rollout determinism in `vLLMOmniHttpServer` and spawned worker subprocesses |
| `actor_rollout_ref.rollout.seed` | `42` | Base seed for actor-rollout floating-point determinism, worker RNGs, and fallback request seeding |
| `reward_model.rollout.full_determinism` | `false` | Enables reward inference determinism (all layers below) |
| `reward_model.rollout.seed` | `42` | Floating-point + per-request sampling seed |
| `reward_model.rollout.name` | — | Use `vllm_omni` (the server with the `_post_init` determinism hook) |
| `reward_model.rollout.temperature` | — | User-configured sampling temperature |
| `reward_model.rollout.top_k` | — | User-configured top-k |
| `reward_model.rollout.top_p` | — | User-configured top-p |

## How it works

Both actor rollouts and GRM scoring run on `vLLMOmniHttpServer` (`rollout.name=vllm_omni`). Reproducibility is enforced across the driver, server actor, and spawned worker subprocesses.

### Env export before `ray.init()`

When determinism is requested by `actor_rollout_ref.rollout.full_determinism=true`, legacy `reward.reward_model.rollout.full_determinism=true`, or any named engine `reward.models.<name>` whose effective rollout config (merging `reward.reward_model.rollout` with per-model `rollout` overrides) has `full_determinism=true`, `main_diffusion_v1.run_diffusion_v1`, `main_diffusion.run_diffusion`, and `main_omni.run_omni` (both V1 and offline paths via `launch_ray_task_runner`) export the job-wide determinism **routing switch** env vars in the main process **before** `ray.init()` via `verl_omni.utils.misc.config.export_full_determinism_env`:

- `VERL_FULL_DETERMINISM=1`, `PYTHONHASHSEED=<seed>`

These are forwarded to every Ray actor via verl's `get_ppo_ray_runtime_env` (the runtime_env forward-list). They must be set before `ray.init()` so actors inherit them — too late if only set inside `_post_init`. The `NaiveRouter` subprocess (a `multiprocessing.Process` forked from an actor) reads `VERL_FULL_DETERMINISM` to activate crc32 routing.

`VLLM_BATCH_INVARIANT=1` is **not** exported job-wide by `export_full_determinism_env`. Instead, each opted-in rollout server (`vLLMOmniHttpServer._post_init` and verl's `vLLMHttpServer.__init__`) sets `VLLM_BATCH_INVARIANT=1` per server before starting its engine, while `get_ppo_ray_runtime_env` defaults it to `"0"` for non-opted-in actors. Keeping the job-wide routing switch separate ensures that enabling `full_determinism=true` on one component (for example, a diffusion actor) does not force batch-invariant kernels or disable TF32 on a co-running non-deterministic vLLM server (for example, an OCR reward worker with `full_determinism=false`). (`actor_rollout_ref.actor.fsdp_config.batch_invariant=true` for true on-policy training remains separate and exports `BATCH_INVARIANT_ENV` job-wide via `export_batch_invariant_env()`.)

The floating-point vars (`CUBLAS_WORKSPACE_CONFIG`, `FLASH_ATTENTION_DETERMINISTIC`, `NCCL_DETERMINISTIC`, `NCCL_ALGO`, `NCCL_PROTO`, `VERL_DISABLE_FLASH_ATTN_CE`) are likewise set inside each opted-in actor's `enable_full_determinism()`, so they do not pollute non-deterministic workers.

### 1. Batch invariance

Each deterministic server sets `VLLM_BATCH_INVARIANT=1` before launching its engine, making a request's output independent of which other requests are co-batched with it. This applies to the generative `/v1/chat/completions` path the GRM uses (unlike vLLM's `/classify` pooling endpoint, which is not covered by batch invariance — that path would require serializing with `max_num_seqs=1`; verl-omni's GRM does not use it).

Coverage is model- and hardware-dependent — see the [vLLM batch invariance docs](https://docs.vllm.ai/en/latest/features/batch_invariance/) (and [tested models](https://docs.vllm.ai/en/latest/features/batch_invariance/#tested-models)). If not covered, set `max_num_seqs=1` to serialize.

### 2. Floating-point determinism

Each deterministic server (`vLLMOmniHttpServer`, reached via `rollout.name=vllm_omni`) applies `enable_full_determinism(seed)` in `_post_init`, before spawning `AsyncOmni`, and exports `VERL_FULL_DETERMINISM=1`, `VERL_SEED=<seed>`, and `VLLM_BATCH_INVARIANT=1` for its child worker processes. Inside each spawned GPU/NPU worker subprocess, `vLLMOmniColocateWorkerExtension.__new__` (and its NPU subclass `vLLMOmniNPUColocateWorkerExtension`) reads `VERL_FULL_DETERMINISM` and `VERL_SEED` and applies `enable_full_determinism(seed)` per worker before model load:

| Setting | Effect |
|---|---|
| `PYTHONHASHSEED` | freezes Python `hash()` / dict ordering |
| `CUBLAS_WORKSPACE_CONFIG=:16:8` | deterministic cuBLAS |
| `FLASH_ATTENTION_DETERMINISTIC=1` | deterministic flash-attn |
| `NCCL_DETERMINISTIC=1` / `NCCL_ALGO=Ring` / `NCCL_PROTO=Simple` | deterministic NCCL |
| `HCCL_DETERMINISTIC=true` / `CLOSE_MATMUL_K_SHIFT=1` | deterministic Ascend NPU collectives and matmul reduction |
| `VERL_DISABLE_FLASH_ATTN_CE=1` | bypass the non-deterministic flash-attn Triton cross-entropy kernel in `logprobs_from_logits` (pure-PyTorch `log_softmax+gather`); not covered by `FLASH_ATTENTION_DETERMINISTIC` (attention backward only) or `torch.use_deterministic_algorithms` (Triton custom ops skip `warn_only`) |
| `VERL_SEED` | read by `vLLMOmniColocateWorkerExtension.__new__` in spawned rollout worker subprocesses to apply `enable_full_determinism` per worker |
| seeded `random` / `numpy` / `torch` / `cuda` RNGs | fixed RNG state |
| `torch.use_deterministic_algorithms(True, warn_only=True)` | deterministic ops |
| `cudnn.deterministic=True, benchmark=False, enabled=False` | deterministic cuDNN |

Because both `VERL_SEED` and `VLLM_BATCH_INVARIANT=1` are set only by a server whose own `full_determinism` is `true` (and are not forced job-wide by `export_full_determinism_env`), enabling determinism on only one component (for example, diffusion actor only or GRM only) does not force deterministic or batch-invariant kernels onto co-running non-deterministic servers.

Each replica uses the same `seed` (not `replica_rank + seed`), so every replica starts from identical state. When `full_determinism=true`, both `ARStrategy` and `DiffusionStrategy` fall back to `rollout.seed` (default `42`) if an incoming request omits `seed`.

### 3. Deterministic routing

The reward router (verl's `NaiveRouter`) is least-loaded; under `VERL_FULL_DETERMINISM=1` it tie-breaks among equally-loaded replicas with `crc32(request_body) % len(candidates)`, so the same request lands on the same replica across runs. Combined with identical per-replica seeds and batch invariance, the same request yields the same output regardless of which replica serves it.

### 4. Per-request sampling seed

`VisualRewardManager` injects `seed = reward_model.rollout.seed` into each GRM request's `sampling_params`. vLLM's OpenAI-compatible endpoint honors the `seed` field, so the same image + same sampling params + same seed yields the same transcription, and therefore the same reward score. This is **controlled pseudorandom** sampling, not greedy — `temperature`/`top_k`/`top_p` are respected, and the seed makes the randomness reproducible.

`do_sample` is **not** a valid vLLM `SamplingParams` key (silently ignored), so it is not passed. `max_tokens` is forwarded from `reward.reward_model.rollout.response_length` (default `2048`) when set, so generation length is stable; unset, the scorer's own output budget applies. One exception: this repository's `compute_score_unified_reward` keeps its 512-token default and ignores `response_length`; raise it with `reward.custom_reward_function.reward_kwargs.sampling_params.max_tokens`.

### 5. Canonical TransferQueue row order (V1 diffusion)

Each V1 diffusion prompt gets a fresh random `uuid4` `uid` per run. Every TransferQueue consumer (`canonicalize_diffusion_tq_meta`, `diffusion_tq_batch_to_dataproto`, `put_dataproto_fields_to_tq`, `DiffusionStepSidecar`, `_read_training_batch`, `_log_rollout_data`) orders multi-row batches by `(gen_batch_seq, prompt_index, session, output)` instead of `uid`, preventing cross-run row permutations that otherwise shift fp32 reduction order and minibatch composition.

### VLM scoring path

Enabling the RM requires an explicit `reward.custom_reward_function` — the trainer raises `ValueError` when `reward.reward_model.enable=true` without one. Use the OCR GRM scorer (`verl_omni/utils/reward_score/genrm_ocr.py::compute_score_ocr`) or provide your own scorer via `path`/`name`.

## Diffusion sampling determinism (V1 sync)

Scope: the V1 `sync` diffusion trainer with SD3.5-Medium LoRA, a fixed `actor_rollout_ref.rollout.seed`, and a fixed `actor_rollout_ref.rollout.algo.sde_window_seed`. Identical prompts, step index, and sampling settings produce identical SDE windows, and the sampling replay below reproduces latents and log-probs bitwise at the scheduler step. The end-to-end trainer replay compares generated images and rewards. A [separate receipt comparison](#transferqueue-rollout-receipt-check) covers trajectory tensors at the TransferQueue write boundary. Rewards agree within the declared tolerance only when the reward model's determinism settings below are configured; a generative reward model without a fixed seed transcribes identical images differently across runs. Cross-hardware bitwise equality and full training determinism are out of scope.

### Window seeding

Per-row rollout seeds derive from the launcher seed and the trainer's global row index, so request packing and worker chunking cannot remap them. The SDE window has one explicit source:

- SD3.5 draws one window per training step from `sde_window_seed + (global_steps - 1)` on a CPU generator, and every rollout in the prompt group shares it. The V1 sync recipe sets the seed explicitly; unset or `null` keeps the per-request draws.
- This path never reads `LOCAL_RANK` or hashes prompt ids to place a window.
- Leaving `sde_window_seed` unset or `null` keeps the per-request-seed window draw; replay then depends on the per-request seeds alone.

Other diffusion pipelines still seed windows from placement (`BAGEL` reads `LOCAL_RANK`) or from prompt ids (Flux / Wan2.2 Dance), so they remain outside this boundary.

### Required settings

| Setting | Value |
|---|---|
| `actor_rollout_ref.rollout.seed` | fixed integer, identical across runs |
| `actor_rollout_ref.rollout.algo.sde_window_seed` | explicit fixed integer; unset or `null` keeps the per-request window draws |
| `actor_rollout_ref.rollout.algo.sde_window_size` / `sde_window_range` | fixed |
| `actor_rollout_ref.rollout.algo.noise_level` / `sde_type` | fixed |
| scheduler and noise schedule | checkpoint defaults, no per-run overrides |
| topology | same device count and placement for both runs |
| `reward.models.ocr.rollout.full_determinism` / `seed` | `true` / fixed integer for named reward models; use the `reward_model.rollout` equivalents on the `reward.reward_model` path |

### Replay check

The seeding contract runs on CPU in CI:

```bash
pytest tests/pipelines/test_sd3_sde_window_seed_on_cpu.py -v
```

Run the V1 SD3.5 recipe twice with identical overrides (including the reward
determinism settings) and separate `trainer.rollout_data_dir` directories.
Use the [rollout artifact comparator](../../tools/consistency_checking/README.md#compare-v1-rollout-images-and-records)
to check a saved step against an independent prompt and sample list. Both runs
must match in decoded image dimensions and pixels, normalized JSONL records
including per-sample rewards, and sample order. A differing `sde_window`
indicates a seeding bug.

### Single-GPU training replay

Run the [layered replay gate](../../tools/consistency_checking/README.md#run-the-single-gpu-sd35-replay)
on demand to compare two independent V1 sync SD3.5 Medium Flow-GRPO updates.
It checks four 384×384 JPEG exports, TQ receipts, the actor's actual inputs,
gradients and updated LoRA weights on one FSDP2 rank. The gate checks
cross-layer row identity and runtime evidence before accepting a pair.
Existing pairs can be compared again on CPU. Strict PyTorch algorithms
apply to the actor update only. This check covers one step on the same GPU.

### TransferQueue rollout receipt check

Use the [V1 rollout receipt comparator](../../tools/consistency_checking/README.md#compare-independent-v1-diffusion-rollouts)
to compare latent, timestep, and rollout log-probability tensor receipts by row
identity and check raw put submission order. The GPU comparison on base
`0b4c8061` used two independent SD3.5 rollouts on one GPU with one worker and four
fixed rows per rollout. Targeted CPU tests cover the later receipt wrapper and
comparator changes. The probe observes the payload at the TransferQueue write
boundary when `put` returns normally. Trainer-side consumption and controller
acknowledgement are outside this check.

## Side Effects

- **Performance**: deterministic kernels are slower and cuDNN benchmarking is disabled; expect throughput loss.
- **Recommendation**: enable for debugging, regression testing, or research only.

## Limitations

- **Batch invariance not directly asserted**: `genrm_ocr` sends one image per `/v1/chat/completions` request serially, so requests are not explicitly co-batched and `VLLM_BATCH_INVARIANT` cannot be reliably triggered or observed in the test. Batch invariance is still set by `_post_init` for correctness; its coverage is model/hardware-dependent (see [vLLM batch invariance docs](https://docs.vllm.ai/en/latest/features/batch_invariance/)).
- **Nondeterministic fallbacks**: some GPU ops have no deterministic implementation. `warn_only=True` emits warnings; these are expected.
- **Multi-replica routing not asserted**: every replica uses the same seed, so replica outputs are identical regardless of routing, and crc32 routing (gated on `VERL_FULL_DETERMINISM`) cannot be distinguished from least-loaded routing by the assertions. Routing correctness is guaranteed by code, not by the test suite.
- **Hardware**: deterministic ops and batch invariance require specific hardware — see the [vLLM batch invariance docs](https://docs.vllm.ai/en/latest/features/batch_invariance/). On unsupported hardware, set `max_num_seqs=1`.
- **Packed diffusion batch invariance pending**: cross-request batch invariance under request packing (`max_num_seqs > 1` or `step_execution=true`) is not yet supported in vLLM-Omni diffusion stages; set `actor_rollout_ref.rollout.max_num_seqs=1` and `actor_rollout_ref.rollout.step_execution=false` for bitwise-aligned diffusion replay.
- **Full E2E training**: diffusion sampling is covered within the V1 `sync` boundary above; unified per-pipeline SDE window seeding and full E2E bitwise-aligned training curves remain future work.
- **Unified policy is not a full-training guarantee**: it derives flags, seeds, and supported batch-invariant settings, but does not by itself guarantee bitwise equality for request completion order, distributed reductions, gradient accumulation, checkpoint resume, or async scheduling. The diffusion-local FSDP engine currently consumes `full_determinism` but not `batch_invariant`; wiring batch-invariant kernels there remains separate work. Megatron engines are rejected.

## Verify

The unified configuration, seed conflict handling, loader generator, parameterized entrypoint ordering, and real generated-config propagation are covered on CPU:

```bash
pytest tests/utils/distributed/test_determinism_on_cpu.py tests/trainer/test_determinism_policy_on_cpu.py -v
```

Component-level actor-rollout and reward checks:

```bash
# CPU contract tests (worker subprocess hook, server/strategy defaults, V0/V1 entrypoint env export)
pytest tests/workers/rollout/vllm/test_vllm_omni_determinism_on_cpu.py \
  tests/trainer/diffusion/test_diffusion_determinism_env_on_cpu.py -v

# GPU actor-rollout two-run replay (2 GPUs)
pytest tests/agent_loop/test_diffusion_rollout_seed_gpu.py -v -s -k full_determinism

# Ascend NPU FlowGRPO V1 two-run E2E determinism smoke (4 or 8 NPUs)
NUM_NPUS=4 bash tests/special_e2e/run_flowgrpo_qwen_image_v1_determinism_npu.sh

# GPU GRM reward determinism
pytest tests/reward_loop/test_visual_reward_manager.py -v -s -k deterministic_reward_reproducibility
```

Each run spins up its own `RewardLoopManager` (fresh RM server process(es) via `ray.init`/`ray.shutdown`). Floating-point determinism (`enable_full_determinism`), `VERL_SEED`, and `VLLM_BATCH_INVARIANT=1` are all set by the RM server's `_post_init` (gated on `full_determinism=true` in the rollout config, which the test propagates via `OmegaConf.open_dict`), so no determinism env vars are needed in the Ray runtime_env. Two variants cover single replica (`test_deterministic_reward_reproducibility_single_replica`) and multi replica (`test_deterministic_reward_reproducibility_multi_replica`). Each asserts:

- **Same seed → bitwise-aligned**: two independent runs with the same seed produce bitwise-equal `rm_scores` (`torch.equal`) and identical `genrm_response`.
