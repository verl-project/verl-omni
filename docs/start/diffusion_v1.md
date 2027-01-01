# Diffusion V1 training

Last updated: 12/29/2026

This guide runs the diffusion V1 trainer in synchronous, colocated-asynchronous or separate-asynchronous
mode using the provided Stable Diffusion 3.5 Medium FlowGRPO OCR recipes.
Qwen-Image FlowGRPO now has a matching V1 sync LoRA recipe as well. The V1
trainer uses TransferQueue and ReplayBuffer to move rollout trajectories into
the training loop. Synchronous mode waits for a complete rollout batch before
each training step. Wan2.2 DanceGRPO on CUDA also defaults to the V1 sync
recipe; see {doc}`../examples/dancegrpo_trainer`.

Since v0.3.0 the V1 trainer is the **default for every diffusion model**:
`trainer.use_v1` defaults to `true`, and `python -m verl_omni.trainer.main_diffusion_v1`
launches it without extra flags. The legacy v0 trainer
(`python -m verl_omni.trainer.main_diffusion` or `trainer.use_v1=false`) is
**deprecated** — see [Legacy v0 trainer (deprecated)](#legacy-v0-trainer-deprecated).

The examples support a single-node NVIDIA GPU setup. Sync mode uses two GPUs for
the colocated actor and rollout plus one reward GPU. Separate-async mode also
requires dedicated standalone rollout GPUs.

## Architecture

![VeRL-Omni Diffusion V1 training architecture](../assets/diffusion_v1_arch.svg)

`main_diffusion_v1` starts the Ray task runner, enables TransferQueue, and selects
the `sync`, `colocate_async` or `separate_async` trainer. The diffusion agent loop
samples media trajectories through the configured rollout backend (commonly vLLM-Omni).
TransferQueue is the center of the online experience data path. A row can hold
prompt/group/session identity, generated media or latents, rollout
log-probabilities, reward scores, extra fields, and policy-step metadata. In
asynchronous modes, prompt records and statuses can also be queued while generation
is pending.

Reward workers called by the agent loop receive the prompt and generated output;
their score returns to the agent loop and is stored with the trajectory row. An
optional colocated reward scorer runs trainer-side after the row is read. The
trainer keeps computed scores, rewards, advantages, returns, and reward
diagnostics in a driver-local sidecar keyed by TransferQueue row. Metrics read
these values from the sidecar, and rollout dumps combine its scores with a
field-projected queue read. ReplayBuffer samples and groups queue rows for actor
training. The trainer computes configured advantages and diffusion loss, then
updates the actor policy.

The main implementation points are `main_diffusion_v1.py`,
`agent_loop/diffusion_agent_loop_tq.py::_write_trajectories_to_tq`,
`trainer/diffusion/v1/trainer_base.py::_train_sampled_batch`, and
`trainer/diffusion/v1/tq_utils.py::DiffusionStepSidecar`. The trainer's
checkpoint manager handles actor/dataloader checkpoints and rollout weight
sync. Colocated and separate asynchronous checkpoints can also snapshot TransferQueue
state. The trainer clears queue rows and their sidecar entries after metric and
rollout-dump handling.

In `sync`, rollout and actor workers are colocated, and each training step waits
for a complete rollout batch before updating the actor and refreshing rollout
weights. In `colocate_async`, a prompt-group backlog spans updates, while rollout
and actor computation take turns on shared GPUs. Routing and admission close
before handoff and reopen after weight/version commit. In `separate_async`, standalone
rollout workers can generate while the actor trains; `parameter_sync_step` controls how many local actor updates happen
before rollout weights are refreshed. Set `sync_compatible=true` to pause
standalone generation during actor updates. The replay buffer handles
asynchronous batch availability and rollout staleness.

The diagram shows the shared online diffusion RL path. Optional old/reference
policy scoring, rollout correction, and reward components depend on the recipe.

## Prerequisites

Install VeRL-Omni and its training dependencies by following the
{doc}`installation guide <install>`. Run all commands below from the repository
root in the same Python environment.

The OCR reward also requires Levenshtein:

```bash
uv pip install -e ".[ocr]"
```

Verify that TransferQueue and the V1 entrypoint can be imported:

```bash
python -c "import transfer_queue; import verl_omni.trainer.main_diffusion_v1; print('Diffusion V1 dependencies are ready')"
```

The package is installed as `TransferQueue` and imported in Python as
`transfer_queue`.

## Prepare the OCR dataset

Set `WORKSPACE` to a writable directory. It defaults to `$HOME` in the run
script:

```bash
export WORKSPACE=${WORKSPACE:-$HOME}
```

Download `train.txt` and `test.txt` from the original
[Flow-GRPO OCR dataset](https://github.com/yifan123/flow_grpo/tree/main/dataset/ocr)
and place them in `$WORKSPACE/data/ocr`. Convert them to parquet files:

```bash
python3 examples/flowgrpo_trainer/data_process/sd3_ocr.py \
  --input_dir "$WORKSPACE/data/ocr" \
  --output_dir "$WORKSPACE/data/ocr/sd3"
```

This creates:

- `$WORKSPACE/data/ocr/sd3/train.parquet`
- `$WORKSPACE/data/ocr/sd3/test.parquet`

See the {doc}`FlowGRPO quickstart <flowgrpo_quickstart>` for the dataset format
and custom-dataset instructions.

## Run V1 sync mode

Launch the V1 SD3.5 Medium LoRA recipe:

```bash
bash examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh
```

The script selects the V1 synchronous path with:

```text
python3 -m verl_omni.trainer.main_diffusion_v1
trainer.use_v1=true
trainer.v1.trainer_mode=sync
```

`trainer.use_v1=true` and `trainer.v1.trainer_mode=sync` are the defaults since
v0.3.0; the scripts keep them for explicitness.
Hydra settings can be appended to the command. For example, to run fewer steps
and disable W&B:

```bash
bash examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh \
  trainer.total_training_steps=10 \
  trainer.logger='["console"]'
```

Checkpoints are written by default to:

```text
checkpoints/flow_grpo/sd35_medium_ocr_lora_v1
```

### Qwen-Image FlowGRPO

Qwen-Image FlowGRPO uses the same V1 sync entrypoint and flags. Launch the
4-GPU LoRA OCR recipe with:

```bash
bash examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_v1.sh
```

Model, LoRA, reward, pipeline, and SDE knobs match the v0 script
`run_qwen_image_ocr_lora.sh`. Prepare the Qwen-Image OCR parquet files as in
the {doc}`FlowGRPO quickstart <flowgrpo_quickstart>` (use `qwenimage_ocr.py`,
not the SD3 converter above). Checkpoints default to
`checkpoints/flow_grpo/qwen_image_ocr_lora_v1`.

### Wan2.2 DanceGRPO (default CUDA recipe)

Wan2.2 DanceGRPO on CUDA now defaults to the same V1 sync trainer:

```bash
bash examples/dancegrpo_trainer/wan22/run_wan22_5b_t2v_hpsv3_v1.sh
```

See {doc}`../examples/dancegrpo_trainer` for dataset and HPSv3 setup. The
legacy v0 auto-detect script (`run_wan22_5b_t2v_hpsv3_auto.sh`) is
**deprecated** for CUDA and remains for NPU.

## Run V1 colocate-async mode

SD3.5 Medium + FlowGRPO can use an asynchronous queue while the actor and
rollout share the same GPUs:

```bash
bash examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_lora_v1_colocate_async.sh
```

The recipe reuses the sync model, loss and OCR reward settings and enables actor
parameter/optimizer offload. It requires `rollout.nnodes=0` and the `naive`
checkpoint backend. There is one weight
sync per trainer step; existing actor PPO mini-batches remain unchanged, and
`train_batch_size` must be divisible by `ppo_mini_batch_size`.

By default, `actor_rollout_ref.rollout.free_cache_engine=true` releases rollout
weights during actor computation. If rollout weights and actor training fit in
GPU memory together, set it to `false` to keep rollout weights resident and avoid
their CPU offload and reload each step. Generation still pauses during actor
computation and resumes after the new weights are installed. Measure peak GPU
memory with the chosen image resolution and actor micro-batch size.
Resident colocate-async requires `step_execution=false`: the pinned engine's
keep barrier supports request-level execution only. Existing separate-async
STEP_BATCH rollouts retain their abort/pause path.

For SD3.5 LoRA runs with available actor memory, pass
`actor_rollout_ref.model.enable_gradient_checkpointing=false` to avoid
recomputing transformer activations during backward. This trades higher
activation memory for less computation; measure peak memory at the chosen
image resolution and actor micro-batch size. The default remains enabled.

`trainer.v1.colocate_async.num_warmup_batches` controls the queued backlog
(default 1; verl's async data actor requires at least 1). Training samples only complete prompt groups.
Before actor computation, the trainer closes routing and aborts unfinished
requests. It sleeps rollout weights when `free_cache_engine=true`. After training, it installs the new
weights and resumes generation before reopening routing. Aborted diffusion
samples restart from their original inputs and seed. When no seed is supplied,
the client chooses one for that sample and reuses it on retry. Partial images,
latents and log-probs are discarded. Waiting for the actor's GPUs does not
consume the retry budget. Exhausted retries fail the whole prompt group, which
the async replay buffer evicts and replaces with one fresh prompt. Completed
rows retain their actual generation version, even if sessions of a group finish
across different steps. A finished group's replay freshness follows its oldest
successful sample, so retries on newer weights do not expire because of the
original prompt submission version. Groups with stale samples still
follow the configured off-policy threshold.

The mode uses the same TransferQueue checkpoint recovery as separate-async.
Reissued groups use the resumed step's rollout seed when configured, and
restored groups count toward warmup. It currently supports FlowGRPO only. It
does not use token continuation or dynamically change GPU allocation.

Explicit admission pauses stay closed through LoRA memory wakeups. Generation
resumes only after adapter installation and model-version commit; a failed
commit leaves admission and routing closed. The default router reports an empty
pool with a typed error, while custom routers retain their own error handling.

`+trainer.v1.colocate_async.request_timeout_s=1800` bounds a whole-sample call
and repeated replay refills during one sampling operation. Expiry propagates as
`TimeoutError`; the trainer settles its background prompt tasks before closing
TransferQueue. Server-side parked calls have the same default timeout, adjustable
with `VERL_OMNI_ADMISSION_TIMEOUT_S`.
Scheduler pause/resume RPCs use `VERL_OMNI_ABORT_ACK_TIMEOUT_S` (default 120
seconds), forwarded to the existing backend transport and device barrier.
Cancellation settles the bounded RPC before propagating. Explicit admission
holds remain closed on timeout or cancellation.

`timing_s/colocate_*` separates routing, abort, sleep, weight synchronization and
resume. `perf/colocate_gpu_handoff_s` sums both handoff directions;
`timing_s/gen` already includes the handoff to the actor. Queue gauges count
prompt groups, and `rollout/trained_trajectories/*` counts retries and backoff
for consumed, non-padding trajectories. Routing-wait and per-attempt logs also
cover work outside the consumed batch. Executed denoising steps discarded by
abort are unavailable from the current request-level engine API.
Handoff timers include validation switches when rewards share the rollout pool;
trained-trajectory throughput excludes validation.

Intermediate denoising recovery is unsupported: the current engine does not
export a resumable request containing scheduler/RNG state and the full training
trajectory. An old latent must never be continued with a newly committed policy.

Run a small pretrained-model smoke with a real JPEG image reward (no OCR reward
GPU required), validation and LoRA checkpoints:

```bash
CUDA_VISIBLE_DEVICES=0 MODEL_PATH=/path/to/stable-diffusion-3.5-medium \
OUTPUT_DIR=/path/to/smoke \
bash tests/special_e2e/run_flowgrpo_sd35_v1_colocate_async.sh

# Continue from the saved queue, dataloader, LoRA and optimizer state.
CUDA_VISIBLE_DEVICES=0 MODEL_PATH=/path/to/stable-diffusion-3.5-medium \
OUTPUT_DIR=/path/to/smoke TOTAL_TRAIN_STEPS=5 \
bash tests/special_e2e/run_flowgrpo_sd35_v1_colocate_async.sh trainer.resume_mode=auto
```

This smoke checks execution and state updates; it does not measure OCR
convergence or establish a throughput advantage over sync.
The diffusion GPU CI group runs this script with `MODEL_PATH` unset
(`run_gpu_smoke_diffusion_e2e.sh`, test 15). The script builds the offline tiny
SD3 checkpoint, so generation, actor updates and checkpoint checks need no
model download.
Named latent and preview outputs follow the {doc}`../advanced/diffusion_media_artifacts`
contract through whole-sample retries and checkpoint recovery.

## Optional training watchdog

The reporting-only watchdog is disabled by default. Enable it with ordinary Hydra
overrides, for example:

```bash
bash examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh \
  trainer.v1.watchdog.enabled=true \
  trainer.v1.watchdog.window_size=3 \
  trainer.v1.watchdog.warmup_steps=5
```

It reads already reduced scalar metrics after each V1 training step. Warnings
include the rule, triggering step, consecutive evidence window and scalar values;
the existing logger also receives `watchdog/alerts`, per-rule
`watchdog/coverage/<rule>`, `watchdog/warmup_remaining`, `watchdog/ignored_step`
and `watchdog/processing_time_s`. Coverage zero means evidence is unavailable or
the rule is disabled. It does not establish that the step was healthy.

With the watchdog on, `enable_nonfinite_grad` defaults to `true`.
Both `enable_reward_zero_grad` and `enable_ratio_out_of_bounds` default to `null`,
which enables them only for `flow_grpo`, `dance_grpo`, `flow_dppo` and `grpo_guard`.
They stay off for DiffusionNFT and distillation. Set either gate to `true` or
`false` to override its default.

- `enable_nonfinite_grad` warns immediately on nonfinite `actor/grad_norm`, including during warmup.
- `enable_reward_zero_grad` requires a complete window with zero reward variation
  in every prompt group, average group size greater than one, reward std at most
  `reward_std_max` and gradient norm at most `grad_norm_max`.
- `enable_ratio_out_of_bounds` warns on a complete window of
  `actor/ratio_mean` outside `[ratio_lower, ratio_upper]`.
- `max_staleness=null` disables the staleness rule. Set an explicit budget to
  warn on sustained `training/off_policy/trajectory_staleness_worst/max` above
  it. The metric is `(global_steps - 1) - min_global_steps` over each nonpadding
  trajectory, then the batch maximum. An on-policy `sync` batch can report
  `-1`: this is valid healthy coverage and can end an alert episode. For example,
  `max_staleness=2` warns after a complete window above `2`, not at `2` or
  `-1`: a submission three outer steps behind the current step has lag `2`
  and is still within that budget. This model-version lag differs from the replay-buffer span
  `global_steps - prompt_global_steps + 1`; the budget is not a span limit.

In `separate_async`, ratio and gradient warnings use metrics aggregated for the
outer training step, not each local actor update.

Defaults are configurable diagnostic heuristics, not CI gates or validated
collapse thresholds. Sustained rules skip five accepted observations after
start/resume, then need three consecutive complete observations. Missing or
invalid prerequisites and forward step gaps break consecutive evidence;
duplicate/older steps are ignored. An episode emits once and can rearm after a
known recovery, with `cooldown_steps=20` between reports. Diagnostics reset on
each `fit`, including checkpoint resume, and are not checkpointed. Only bounded
scalar history is retained; the watchdog never changes training inputs, RNG,
optimizer state, checkpoints, scheduling or job lifetime, and needs no LLM service.

## Run V1 separate-async mode

Launch the separate-async recipe:

```bash
bash examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_lora_v1_separate_async.sh
```

This mode runs standalone rollout workers on dedicated GPUs. For
`parameter_sync_step=N`, each outer step consumes `N` complete PPO mini-batches,
keeps `π_old` fixed at the cycle-start actor weights, and synchronizes rollout
weights once after all `N` actor updates. Configure batch sizes with:

```text
data.train_batch_size =
    trainer.v1.separate_async.parameter_sync_step *
    actor_rollout_ref.actor.ppo_mini_batch_size
```

For example:

```bash
PARAMETER_SYNC_STEP=4 \
TRAIN_BATCH_SIZE=8 \
bash examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_lora_v1_separate_async.sh
```

`sync_compatible=true` pauses standalone generation during actor updates. It
requires `num_warmup_batches=0`, which verl's async data actor rejects when the
watermark defaults to it (the in-flight watermark must be positive); set it to
`false` to retain rollout/training overlap.

### Weight-sync backends

Separate-async mode requires a non-naive
`actor_rollout_ref.rollout.checkpoint_engine.backend` for the trainer ->
standalone rollout weight sync. `nccl` (the default in the recipes above)
broadcasts the full model every sync. `omni_delta_sharded` instead broadcasts
only the weights that changed since the last sync: the first (seed) sync
streams the full export, steady syncs ship sparse (position, value) updates,
and the rollout verifies a per-flush checksum and applies them in place. RL
updates are highly sparse in BF16, so steady-state payloads shrink to the
per-step changed ratio while the rollout weights stay bit-identical to a full
broadcast.

The backend is a verl-omni subclass of verl's `DeltaShardedCheckpointEngine`
(verl gates the raw `delta_sharded` name to sglang rollouts, so
`omni_delta_sharded` resolves through verl's `CheckpointEngineRegistry`). The
subclass re-declares the wire as the stock `named_tensors` bucketed stream and
flattens each flush's sentinel tensors into it. verl's `CheckpointEngineWorker`
and the inherited vLLM `ServerAdapter` weight sender drive the sync; the omni
adapter requests checked replies for IPC updates. The vllm-omni worker
extension routes the stream by sniffing the first bucket and
applies flushes in place through verl's delta loader.

`omni_delta_sharded` is gated: it requires `separate_async` mode and full-weight
training (LoRA configs raise at startup, since adapter sync is already small),
QAT exports are refused, and fused-MoE rollout models raise at the first sync
(the sparse in-place apply does not reproduce their checkpoint-layout reload).
The SD3.5-Medium full-weight recipe is:

```bash
bash examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_v1_separate_async_delta.sh
```

This backend is covered by CPU unit tests only so far; the sparsity preflight
and a bit-exact GPU smoke against the `nccl` backend are pending (RFC #38).
The same recipe doubles as the A/B harness: `CKPT_BACKEND=nccl` runs the
identical full-weight configuration over a full broadcast.

```bash
CKPT_BACKEND=nccl bash examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_v1_separate_async_delta.sh
```

Watch `checkpoint_engine/changed_ratio` and `checkpoint_engine/payload_mbytes`
in the trainer metrics to confirm the sparsity premise holds for a given model
and optimizer before relying on the speedup.

### Model-agnostic LoRA policy snapshots

In `separate_async` mode, FSDP2 and VeOmni can save CPU snapshots containing
only trainable parameters, including those outside the LoRA layers. The
snapshot tests use Qwen-Image, but the same rules apply across model
architectures. No new configuration is required.

Both the model and `policy_state_adapters` must list `default` as the only
LoRA adapter. The sequence parallel size must be 1, and the native FSDP2
CPU offload policy must be disabled. Each actor rank needs at least one
frozen parameter and one trainable `DTensor`. If any rank is ineligible
at save time, all ranks save a full snapshot. FSDP1 always saves full snapshots.

With manual parameter offload, the worker still materializes the actor.
Restoring the cycle-start `π_old` or the current actor works as before.
If the trainable parameter set or shard layout changes, the worker rejects
the restore before copying any parameters. Snapshot copy and restore
failures are reported across actor ranks before the RPC returns.
A failed save preserves the previous snapshot. A restore can fail after some
local shards were copied: the training step fails rather than continuing with
mixed weights; this does not provide transactional rollback or recovery from
a failed process or accelerator collective.

For steady-state, unmerged LoRA weight synchronization with manual actor
parameter offload, the actor first gathers independent CPU adapter tensors and
offloads parameters and runs synchronized cache cleanup before waking rollout weights.
This avoids overlapping actor and colocated rollout weight residency. It trades
gather/wakeup overlap for GPU memory headroom; it does not change snapshot
contents or guarantee that every model/configuration fits. First base sync,
merged LoRA and non-offloaded paths retain their existing synchronization order.

To measure snapshot overhead with a locally available pretrained Qwen-Image
checkpoint, run the standalone benchmark outside fast CI:

```bash
torchrun --standalone --nproc-per-node=2 tools/trainable_snapshot_benchmark/benchmark_trainable_snapshot.py \
    --model /path/to/Qwen-Image --output /tmp/qwen-snapshot-60-offload \
    --run-id qwen-image-depth60-offload-20260911-a \
    --checkpoint-revision FULL_MODEL_COMMIT --source-revision FULL_CODE_COMMIT \
    --checkpoint-manifest /path/to/transformer-shards.manifest \
    --layers 60 --lora-rank 64 --sync-steps 3 --warmup 2 --repeats 10 --offload
```

Use a fresh output directory for each run. Omit `--offload` for GPU-resident
parameters. Depths 10 and 30 select prefixes of the original pretrained
transformer, preserving its width; these are not full-model quality benchmarks.
The script requires Linux/glibc and exactly two CUDA ranks. Budget host memory
for two retained snapshots, temporary cloning, and manual offload, in addition
to model loading; the tiny regression's memory allocation is not sufficient.
Both source and model directories must be Git checkouts at the declared
revisions. The manifest has one `path|bytes|sha256` row per transformer shard,
obtained from that revision's Git LFS pointers. Every shard is hashed before
loading; the source/metrics bundle is also digested. The fixed matrix uses
depth 10/30/60, rank 64, seed 20260911, sync steps 3, two warmup pairs and ten
timed pairs. Change the experiment contract before adding another setting.
Before CUDA or NCCL initialization, rank zero creates the output directory,
verifies all pinned metadata and shard hashes, and atomically publishes a
self-identifying run manifest plus preflight status. Other ranks independently
verify their imported source checkouts and wait up to 900 seconds for that
same run ID. Every partial and final result references the manifest digest.

The benchmark loads once per depth/offload run and alternates full/trainable
snapshot pairs. `summary.json` reports the slowest-rank latency per pair;
`result-rank*.json` retains raw timings, exact tensor payloads, and a separate
5-ms sampled RSS/GPU-memory pass. RSS is allocator-sensitive and sampled, not
an exact peak. Bootstrap intervals describe repeats in that allocation, not
independent runs. Forward/backward, rollout and reward are excluded, so
`training_cycle_fraction` is unavailable and no end-to-end speedup is implied.

### Hybrid rollout switching

The colocated rollout replicas share GPUs with the actor. By default they are
lent to generation only during validation: they start in rollout mode after
initialization and are reclaimed (removed from the load balancer, in-flight
requests aborted, slept) before the warmup batches are fed. Validation lends
them out again and the next step reclaims them.

Enable dynamic switching so the trainer also lends them to the next step's
generation whenever the replay buffer is short:

```bash
SYNC_COMPATIBLE=false bash examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_lora_v1_separate_async.sh \
    trainer.v1.separate_async.hybrid_rollout.enable_switch=true
```

At the end of a step, the trainer syncs the standalone replicas as usual and
then estimates how many prompt groups the next step still misses. If the
expected wait exceeds the recent cost of a switch round trip, it installs the
new actor weights into the colocated replicas, resumes them, and registers them
with the standalone load balancer. The next step submits its prompts, waits
until `switch_threshold_ratio * train_batch_size` groups (at least one
mini-batch) are sampleable, and reclaims the replicas. Aborted diffusion
samples are retried as whole samples on the remaining replicas. Switching
happens at most once per step; `adaptive_switch_threshold` raises the
threshold after sustained sampling waits and lowers it after calm steps.

`enable_switch=true` requires `sync_compatible=false` and
`actor_rollout_ref.rollout.disaggregation.enabled=false`. The remaining
knobs follow the upstream `HybridRolloutSwitchConfig` defaults:
`switch_threshold_ratio`, `adaptive_switch_threshold`,
`switch_threshold_step_up`, `switch_threshold_step_down`,
`switch_threshold_release_steps`, and `switch_cost_window_size`.

Logged metrics: `timing_s/switch_wait`, `timing_s/switch_to_rollout`,
`timing_s/switch_to_trainer`, `separate_async/switch/*`, and
`separate_async/decision/*`.

This is the v1 analog of verl's fully_async_policy
`DynamicResourceController` (verl#6556). That controller is not wired on
`main_diffusion_v1`; setting `async_training.use_dynamic_resource_scheduling=true`
raises at startup.

### Checkpoint recovery

Separate-async checkpoints save TransferQueue next to the actor and
dataloader (`global_step_N/transfer_queue/`). Resume with
`trainer.resume_mode=auto` (or `resume_path`) restores queued prompt groups,
re-issues pending and running groups, and tops warmup up to
`num_warmup_batches * train_batch_size` instead of enqueueing that many new
batches. Requires TransferQueue 0.1.11. Sync mode does not write a queue
snapshot. Old checkpoints without `transfer_queue/` warn and start the queue
empty.

Streaming refill already uses `data.gen_batch_size=1` in `separate_async`
(and whenever exact incomplete-group refill is on). Do not set a larger
`gen_batch_size` expecting it to stick; the trainer overrides it.

Throughput metrics of every `separate_async` run, with switching on or off, now
also count the standalone rollout GPUs in the denominator, so they read lower
than earlier runs of the same recipe.

Reclaiming waits for the batch the colocated replicas are executing to
finish: the diffusion engine runs whole request batches and only then
processes the abort and the sleep, so `timing_s/switch_to_trainer` includes
up to one batch of generation. The tiny smoke covers this path:

```bash
ENABLE_SWITCH=1 NUM_WARMUP_BATCHES=1 \
bash tests/special_e2e/run_flowgrpo_qwen_image_v1_separate_async.sh
```

## How TransferQueue supports the V1 trainer

TransferQueue (pip package `TransferQueue`, imported as `transfer_queue`) is the
streaming queue the V1 control plane uses to hand rollout data to the trainer.
Every V1 diffusion run depends on it:

1. **Force-enabled lifecycle.** The yaml default `transfer_queue.enable` is
   `false`, but a V1 launch force-sets it to `true` before `ray.init()` — a V1
   run cannot start without TransferQueue. `ray.init` then exports
   `TRANSFER_QUEUE_ENABLE=1` through the Ray runtime env so all workers join the
   same queue, and the task runner wraps training in `tq.init(config.transfer_queue)`
   … `tq.close()`. If Ray workers report `ModuleNotFoundError: No module named
   'transfer_queue'`, stop the cluster (`ray stop`) and relaunch from the
   environment where TransferQueue is installed.
2. **Rollout-side producer.** The diffusion agent loop ships a TransferQueue
   writer (`diffusion_agent_loop_tq.py`) that serializes each finished rollout
   session — prompts, latents, rewards, and an explicit allowlist of extra
   fields (e.g. `img_shapes` for Qwen-Image 2D RoPE). The allowlist is
   intentional: silently forwarding unknown fields has broken metadata before,
   so new fields must be added there explicitly.
3. **Trainer-side consumer.** The trainer converts queued rows back to
   `DataProto` batches (`tq_utils.diffusion_tq_batch_to_dataproto`) and feeds
   them to the ReplayBuffer, which drives `sync` batching, staleness eviction,
   and `separate_async` partial rollout.
4. **Tuning.** `transfer_queue.backend.SimpleStorage.total_storage_size` caps
   how many experience samples the default backend holds;
   `num_data_storage_units` sets the in-memory storage units; metrics can be
   exposed via `++transfer_queue.metrics.*` (the block is not listed in the
   config tree; see [RL-Insight](rl_insight.md)). See [Important settings](#important-settings).

Omni models get the same support through verl's `TaskRunnerV1`
(`python -m verl_omni.trainer.main_omni`); omni inherits verl's TransferQueue
setup and requires TransferQueue >= 0.1.11 for async checkpoint resume.

## Important settings

- `trainer.use_v1` (default `true` since v0.3.0) selects the V1 trainer; setting
  it to `false` explicitly selects the deprecated legacy v0 trainer.
- `trainer.v1.trainer_mode` selects `sync`, `colocate_async` or `separate_async`.
- `trainer.v1.worker_side_trajectory` (default `false`) fetches trajectory
  tensors on the actor/ref workers instead of on the driver. Use it with V1
  `sync` policy-gradient training and rollout-side rewards, without teacher
  scoring. The driver retains training metadata and timesteps; dump-only
  media stays in TQ for the separate dump read. Validation keeps its full read.
  The SD3.5 FlowGRPO and Wan2.2 DanceGRPO sync recipes set
  `actor_rollout_ref.model.trajectory_fields.required` and `.optional`.
  For custom recipes, declare the tensors the training pipeline consumes,
  including embedding masks and any CFG inputs. Missing required fields
  raise without reading the full row.
- `trainer.v1.trajectory_cache_max_bytes` (default `0`) enables CPU trajectory
  reuse with `worker_side_trajectory=true`. It caps retained tensor storage per
  worker between actor inference and update. For example, `67108864` allows
  64 MiB per rank. The cache holds one shard from the current sampled batch.
  A colocated reference can reuse it when its ordered rows and field projection
  match. The update releases the entry, and oversized shards use the regular
  TransferQueue read. Driver-computed log-probs, advantages, and call metadata
  continue to come from the current request.
- `trainer.reuse_proximal_anchor` (default `false`) takes the old log-probs of
  each step's first mini-batch from its own training forward, which runs before
  any optimizer step, and skips their separate `old_log_prob` forward. Later
  mini-batches still get theirs before the first update, so the anchor stays
  fixed. One update per step (`train_batch_size == ppo_mini_batch_size`) drops
  the stage, two halve it, and `separate_async` reuses the first of its
  `parameter_sync_step` local updates. Startup refuses the flag unless the run
  uses the V1 trainer with `algorithm.trainer_type=policy_gradient`,
  `actor_rollout_ref.model.model_type=diffusion_model`, an FSDP actor,
  `ppo_epochs=1`, `shuffle=false`, a loss that reads the old log-probs and an
  estimator that reads neither `old_log_probs` nor `old_prev_sample_mean`, with
  rollout correction (bypass, IS or RS) off in both `algorithm` and
  `actor_rollout_ref.actor` and `omni_skip.old_log_prob` disabled. The first
  update also refuses any active dropout in the actor, such as the
  `lora_dropout` of a LoRA loaded from `model.lora_adapter_path`.
  A step runs the ordinary stage for all rows when its batch was padded or the
  rows left per rank do not fill whole micro-batches of
  `rollout.log_prob_micro_batch_size_per_gpu`
  (`actor.ppo_micro_batch_size_per_gpu` when that is null).
  `actor/proximal_anchor_reused` reports the share of rows reused.
  `rollout_corr/*` covers the rows with a separate forward, or every row after
  the update when there is none.
- `trainer.v1.separate_async.parameter_sync_step` controls the number of local
  actor updates per rollout-weight synchronization cycle.
- `trainer.v1.separate_async.hybrid_rollout.enable_switch` lends the colocated
  rollout replicas to generation between steps when the replay buffer is
  short.
- `actor_rollout_ref.rollout.agent.num_workers` controls the rollout worker
  count.
- `trainer.v1.sampler.drop_incomplete_groups=true` evicts a training prompt
  group when any of its rollout sessions fails and submits the same number of
  replacement prompts. This policy is supported only with
  `trainer.v1.trainer_mode=sync`; validation sampling is unchanged.
- `trainer.v1.sampler.max_incomplete_group_refill_rounds` bounds consecutive
  replacement rounds within one training sample call. Exact refill uses a
  generation batch size of one while the policy is enabled.
- With the default `drop_incomplete_groups=false`, `sync` training also
  samples the surviving rows of a group whose other sessions failed.
  Policy-gradient losses pad the batch and center each group on its own mean,
  so a lone survivor gets zero advantage. Direct-preference losses skip the
  padding: Online DPO keeps one pair from each group with at least two rows
  and raises if no pair is left, while DiffusionNFT, OmniNFT and AWM keep
  every surviving row. Their update fails when the actor data-parallel size
  does not divide the row count. DGPO, CRD and DiffusionART require
  `drop_incomplete_groups=true`.
- `transfer_queue.backend.SimpleStorage.total_storage_size` controls the
  maximum number of experience samples held by the default backend.
- `transfer_queue.backend.SimpleStorage.num_data_storage_units` controls the
  number of in-memory storage units.

The configurable incomplete-group refill policy above applies to `sync` mode.
In both async modes, the upstream async replay buffer automatically evicts and
replaces stale or failed prompt groups.

## Legacy v0 trainer (deprecated)

The legacy v0 diffusion trainer — launched by
`python -m verl_omni.trainer.main_diffusion` or by
`trainer.use_v1=false` — is **deprecated for every model** since v0.3.0:

- Every v0 launch of a path that has a V1 equivalent emits a
  `DeprecationWarning`; the v0 trainer will be removed in a future release.
- Models without a landed V1 recipe (tracked in
  [verl-project/verl-omni#389](https://github.com/verl-project/verl-omni/issues/389))
  keep working on v0 until their port lands; the warning is expected there.
  Their scripts pin `trainer.use_v1=false` explicitly, so the launch stays on
  v0 even if the entrypoint is swapped to `main_diffusion_v1`.
- **Stays on v0 by design** (no warning, no V1 planned): diffusion offline DPO
  (`examples/dpo_trainer/sd35/`) and omni offline DPO
  (`algorithm.sample_source=offline` + `algorithm.trainer_type=direct_preference`).

Migrating a v0 recipe to V1 sync takes three lines — swap the entrypoint and
the two (now-default) switches:

```text
python3 -m verl_omni.trainer.main_diffusion   ->  python3 -m verl_omni.trainer.main_diffusion_v1
trainer.use_v1=false                          ->  trainer.use_v1=true
trainer.v1.trainer_mode=sync
```

Batch math is unchanged for `sync`; `separate_async` adds the
`train_batch_size = parameter_sync_step * ppo_mini_batch_size` identity
described above.

## Troubleshooting

Ray workers cannot import `transfer_queue`
: Stop the existing Ray cluster with `ray stop`, activate the environment where
  TransferQueue is installed, and launch the recipe again.

A diffusion rollout still uses old LoRA weights after an update
: For a V1 diffusion rollout that syncs an unmerged PEFT adapter, capture
  the same LoRA A tensor on one rank at the actor, at each sender, and at
  the receiver, then read the layer's active device buffer. Read that buffer
  after the request selects its adapter and before the model runner starts
  denoising. Record the update, transfer, request, stage, worker instance,
  and active adapter IDs alongside the tensor name, dtype, and coordinates.
  Merged LoRA loads full weights and has no adapter buffer to sample.

  Sample the tensor passed to verl's `BucketedWeightSender.async_send_weights`.
  That call uses CUDA IPC, or shared memory on devices that do not support
  IPC. Colocated sync reaches it from the actor, either directly or through
  `ServerAdapter.update_weights`. Separate-async publishes first through the
  checkpoint engine's `send_weights`; the rollout then calls
  `async_send_weights` from `ServerAdapter.update_weights`. Sample that engine
  payload as its own hop. The receiver is the bucket callback in
  [`vLLMOmniColocateWorkerExtension.update_weights_from_ipc`](../../verl_omni/workers/rollout/vllm/utils/colocate.py).
  Those hops carry the exported A values. After the receiver callback,
  `add_lora` may rename or reorder tensors, and it folds `alpha / rank`
  into B when that ratio is not 1. The active A slot matches that post-map
  A when `slice_lora_a` does not shard it, including `tp_size` of 1 and
  layers that return A unchanged. Otherwise compare the slot to that rank's
  slice. Do not compare active B to the received B. The scale fold, a mapper
  reorder, and the request scale — multiplied at bind, or stored separately
  on the epilogue-scale path — are expected.
  For request-level execution, read the active buffer in
  `DiffusionWorker.execute_model` or `DiffusionWorker.execute_model_batch`
  after `set_request_adapter` and before the model runner call. For step
  execution, read it in `DiffusionWorker.execute_stepwise` after
  `_activate_step_lora` and before that method's model runner call.

  If the actor and the first sender disagree, inspect which adapter snapshot
  the publisher selected. If a sender and the next hop disagree, inspect that
  hop's transport and tensor lifetime. If the receiver and the active layer
  disagree, inspect adapter activation and slot binding. A difference that is
  only a post-receive rename or reorder, the `alpha / rank` fold, a
  tensor-parallel slice, or the request scale is that transform.
  Acknowledgements for intermediate buckets let the sender
  continue. The final acknowledgement marks the end of reception. The
  extension registers the collected adapter after `receive_weights` returns.
  The active-layer readback shows which sampled bytes the request can use.
  After a correction, resend the intended update to the same worker and check
  a fresh request. Treat a missing readback as incomplete evidence. A
  matching slice establishes agreement for those sampled bytes.
