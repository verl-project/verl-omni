# Profiling diffusion and Omni V1 training in VeRL-Omni

Last updated: 12/21/2026.

VeRL-Omni reuses the profiler subsystem from upstream
[verl](https://github.com/verl-project/verl) (`verl.utils.profiler`) and exposes
the same configuration surface for both the diffusion trainers and Omni V1
trainers (`omni_trainer.yaml` and `omni_megatron_trainer.yaml`). Four profiling
tools are supported:

| Tool          | Backend                                    | Use case                                  |
|---------------|--------------------------------------------|-------------------------------------------|
| `nsys`        | NVIDIA Nsight Systems                      | End-to-end CUDA / kernel timeline tracing |
| `npu`        | Ascend NPU profiler                       | NPU / CPU operator and memory profiling  |
| `torch`       | `torch.profiler`                           | PyTorch-level CPU / CUDA / op profiling   |
| `torch_memory`| `torch.cuda.memory._dump_snapshot`         | CUDA memory allocation snapshots          |

## Configuration overview

Profiling is controlled by two layers of configuration that mirror upstream
verl conventions:

1. **Global** profiler config under `global_profiler` in
   [`diffusion_trainer.yaml`](https://github.com/verl-project/verl-omni/blob/main/verl_omni/trainer/config/diffusion_trainer.yaml),
   [`omni_trainer.yaml`](https://github.com/verl-project/verl-omni/blob/main/verl_omni/trainer/config/omni_trainer.yaml),
   and
   [`omni_megatron_trainer.yaml`](https://github.com/verl-project/verl-omni/blob/main/verl_omni/trainer/config/omni_megatron_trainer.yaml).
   Selects the tool, the steps to profile, the output directory, and global
   tool-specific options (e.g. nsys controller / worker options).
2. **Per-role** profiler config under
   `actor_rollout_ref.{actor,ref,rollout}.profiler` (plus `critic.profiler` for
   Omni V1 critics). Diffusion configs inherit defaults from
   [`profiler/profiler.yaml`](https://github.com/verl-project/verl-omni/blob/main/verl_omni/trainer/config/profiler/profiler.yaml),
   while Omni V1 configs compose upstream verl defaults, selecting which ranks
   to profile and the role-local tool config.

Trainers automatically start and stop collection for steps selected by the
global `steps` list. Both Diffusion V1 and Omni V1 keep the worker profiling
window open across `step()`, post-step checkpoint saving, and weight
synchronization (`on_step_end()`), and close non-continuous windows before
validation.

### Global profiler fields

```yaml
global_profiler:
  _target_: verl.utils.profiler.ProfilerConfig
  tool: null                     # one of: nsys, npu, torch, torch_memory (null disables)
  steps: null                    # e.g. [1, 2, 5]
  perf_profiler_trigger:
    enabled: false               # Diffusion V1 sync and Omni V1 sync
  profile_continuous_steps: False
  save_path: outputs/profile
  relocate_results: False
  finish_hook_cmd: null
  finish_hook_all_ranks: False
  finish_hook_ranks: []
  global_tool_config:
    nsys: { ... }                # see below
    torch_memory: { ... }
```

The following optional fields control result relocation and finish commands.

| Field | Default | Purpose |
| --- | --- | --- |
| `relocate_results` | `False` | Gather supported backend artifacts into `save_path` when collection stops. |
| `finish_hook_cmd` | `null` | Optional shell command for training workers to run after profiling finishes. `null` disables the command. |
| `finish_hook_all_ranks` | `False` | Run the finish command on every profiled rank when enabled. |
| `finish_hook_ranks` | `[]` | Explicit profiled ranks on which to run the finish command. |

### Per-role profiler fields

```yaml
actor_rollout_ref:
  actor:
    profiler:
      tool: torch                # nsys, npu, torch, torch_memory
      enable: False
      all_ranks: False
      ranks: []
      tool_config:
        npu:
          contents: []           # npu, cpu, memory, shapes, module, stack
          level: level0
          analysis: True
          discrete: False
          profile_token_start: null
          profile_token_end: null
        nsys: { discrete: ... }
        torch:
          contents: []           # cuda, cpu, memory, shapes, stack
          discrete: False
        torch_memory:
          trace_alloc_max_entries: 100000
          stack_depth: 32
```

The same block exists under `actor_rollout_ref.ref.profiler`,
`actor_rollout_ref.rollout.profiler`, and (in Omni V1) `critic.profiler`.
Generation runs in separate vLLM-Omni server processes, not in the actor worker,
so it has its own profiler driven by `actor_rollout_ref.rollout.profiler` (see
recipe 5).

In diffusion V1, distillation teachers participate in the training-worker
profiling lifecycle. Standalone teachers (`distillation.nnodes > 0`) use
`actor_rollout_ref.ref.profiler`; teachers colocated with the actor use the
actor's profiler configuration. In Omni V1 `omni_sync`, the reference policy is
colocated with the actor worker group (`actor_rollout_ref.actor.profiler`).
Shared worker groups are started and stopped once per profiling window.

Global values for `save_path`, `relocate_results`, and `finish_hook_*` provide
defaults for the per-role configs. Set a field under
`actor_rollout_ref.actor.profiler.<field>` to override it for the actor.
For example, `global_profiler.relocate_results=True` enables result relocation
for roles inheriting that value; an actor override of `False` disables it
for the actor only.

To configure an actor-only finish command, set
`actor_rollout_ref.actor.profiler.finish_hook_cmd` and
`actor_rollout_ref.actor.profiler.finish_hook_ranks='[0]'`. Rank 0 must also
be selected for actor profiling. See [Implementation notes](#implementation-notes)
for finish-command timing.

Use plain `key=value` overrides for fields in the composed config. For the
trigger's built-in tuning options, use the append syntax shown in
[Step-time regression profiler trigger](#step-time-regression-profiler-trigger).

## Quick recipes

The following GPU recipes add CLI overrides on top of
`examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora.sh`.
The PyTorch actor and rollout options also apply to diffusion V1 GPU launchers
in `sync` and `separate_async` modes.

### 1. PyTorch profiler — end-to-end

Capture a single trace per profiled step (combined CPU + CUDA activities).

```bash
global_profiler.tool=torch \
global_profiler.steps=[1,2,5] \
global_profiler.save_path=./outputs/profile \
actor_rollout_ref.actor.profiler.enable=True \
actor_rollout_ref.actor.profiler.all_ranks=True \
actor_rollout_ref.actor.profiler.tool=torch \
actor_rollout_ref.actor.profiler.tool_config.torch.contents=[cpu,cuda] \
actor_rollout_ref.actor.profiler.tool_config.torch.discrete=False
```

The traces land under `outputs/profile`. View them in
[Perfetto UI](https://ui.perfetto.dev/) or `chrome://tracing`.

### 2. PyTorch profiler — discrete (per-stage)

Discrete mode produces one database per `@DistProfiler.annotate`-decorated
function within a step, which is useful when zooming into a specific phase.

```bash
global_profiler.tool=torch \
global_profiler.steps=[3] \
actor_rollout_ref.actor.profiler.enable=True \
actor_rollout_ref.actor.profiler.ranks=[0] \
actor_rollout_ref.actor.profiler.tool=torch \
actor_rollout_ref.actor.profiler.tool_config.torch.discrete=True \
actor_rollout_ref.actor.profiler.tool_config.torch.contents=[cpu,cuda]
```

### 3. CUDA memory snapshots (`torch_memory`)

The `torch_memory` tool records allocation history and dumps a snapshot at the
end of each profiled step. Visualize the resulting JSON files at
[pytorch.org/memory_viz](https://pytorch.org/memory_viz).

```bash
global_profiler.tool=torch_memory \
global_profiler.steps=[1,2] \
actor_rollout_ref.actor.profiler.enable=True \
actor_rollout_ref.actor.profiler.all_ranks=True \
actor_rollout_ref.actor.profiler.tool=torch_memory
```

### 4. NVIDIA Nsight Systems (`nsys`)

Nsight requires `nsys` to be installed on every node and the `nvtx` and
`matplotlib` Python packages available in the training environment
(`pip install nvtx matplotlib`). The trainer's timing ranges use named colors
such as `brown`, which `nvtx` can only resolve through `matplotlib`; without it
the first profiled step fails with `Invalid color brown`.

```bash
global_profiler.tool=nsys \
global_profiler.steps=[1,2] \
global_profiler.profile_continuous_steps=True \
actor_rollout_ref.actor.profiler.enable=True \
actor_rollout_ref.actor.profiler.all_ranks=True \
actor_rollout_ref.actor.profiler.tool=nsys
```

When `global_profiler.tool=nsys` and `steps` is non-empty, the legacy FlowGRPO
entrypoint (`python -m verl_omni.trainer.main_diffusion`) launches the Ray
TaskRunner under `nsys` using the `controller_nsight_options` from
`global_profiler.global_tool_config.nsys`.
Workers use `capture-range: cudaProfilerApi`, and the trainer starts and stops
their collection around the configured steps. The controller records the full
TaskRunner lifetime when its Nsight options do not specify a capture range. To
restrict controller collection to the configured steps, add these options:

```bash
+global_profiler.global_tool_config.nsys.controller_nsight_options.capture-range=cudaProfilerApi \
+global_profiler.global_tool_config.nsys.controller_nsight_options.capture-range-end=null \
+global_profiler.global_tool_config.nsys.controller_nsight_options.kill=none
```

When controller `capture-range-end` is null, it is resolved to the number of
discrete profiled steps or contiguous step groups before Ray starts the
TaskRunner.

Diffusion V1 profiling has been validated with the NPU and PyTorch
(`tool=torch`) backends. Nsight (`tool=nsys`) has been validated on V1 for
worker-side capture only: the actor ranks record the configured steps and
write one report each. V1 does not implement controller capture start/stop
calls, so controller `capture-range=cudaProfilerApi` is rejected when Nsight
profiling steps are configured; the controller report covers the whole
TaskRunner lifetime. This restriction does not apply to worker-side capture
settings.

`*.nsys-rep` files are written by Ray under
`/tmp/ray/session_latest/logs/nsight/` on each node (this path is fixed by
Ray). Open them with `nsys-ui`.

### 4a. Continuous `old_log_prob` and `update_actor` timeline

Use the dedicated Qwen-Image recipe to inspect Python control flow while the
controller waits for old-log-prob inference or an actor update:

```bash
bash examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_fsdp2_benchmark_nsys.sh
```

The default run trains for three steps and captures them in one continuous
window. Step 2 is the best steady-state sample: step 1 includes profiler
startup, while step 3 closes the capture. The recipe profiles the Ray
`TaskRunner` and ActorRollout rank 0 with Python stack sampling and NVTX. Set
`PROFILE_RANKS=all` only for a follow-up rank-straggler investigation. The
controller and actor workers each use one CUDA-profiler start/stop pair around
the same continuous window.

The recipe uses 20 Hz Python stack sampling. Python GIL events, OS-runtime
events, native CPU sampling, and context-switch events remain disabled to keep
the diagnostic focused and low overhead.

Although the recipe sets `trace="nvtx"`, `capture-range=cudaProfilerApi`
requires CUDA tracing for `cudaProfilerStart` and `cudaProfilerStop`. Nsight
Systems therefore enables CUDA tracing automatically for both the controller
and workers. The GUI only shows **CUDA API** and **CUDA HW** tracks when the
report contains corresponding CUDA activity. The controller in the example
below has no such tracks, while the worker does. Setting
`cuda-memory-usage=false`, `sample=none`, or `cpuctxsw=none` does not disable
CUDA tracing; those options disable CUDA memory-usage tracking, native CPU
sampling, and context-switch tracing, respectively.

The following screenshot shows aligned controller and worker reports from an
example capture:

![Aligned Nsight Systems controller and worker timelines](../assets/nsys_controller_actor_timeline.png)

In the controller process:

- **NVTX** ranges show the duration of each training phase.
- **Python Backtrace** shows individual sampling points after zooming in on the
  timeline. Hover over a sampling point to see its captured Python call stack.

The worker process has the same **NVTX** and **Python Backtrace** information.
It also has these tracks:

- Expand **CUDA HW** with the triangle on the left, then zoom in to see the
  kernels executed on each CUDA stream.
- Zoom in on **CUDA API** to see each host-side CUDA API call.

> [!WARNING]
> The recipe does not set `discard-environment` because the option is not
> available in every Nsight Systems release. If your version supports it, you
> can set it to `true` for both the controller and workers:
>
> ```bash
> +global_profiler.global_tool_config.nsys.controller_nsight_options.discard-environment='"true"' \
> +global_profiler.global_tool_config.nsys.worker_nsight_options.discard-environment='"true"'
> ```
>
> Without this option, reports may contain environment variables such as
> `HF_TOKEN`, so take care when sharing report files.

Ray writes one report per target process. A unique capture ID prevents stale
files in a reused Ray session from entering the result, and the recipe waits
for stable reports before copying them into `$RUN_DIR/nsight_update_actor`.
Open the controller and actor reports together with Nsight Systems' multi-report
view. For reports collected on one host, prefer `TSC` alignment and verify the
alignment source in **Analysis Summary**. `UTC` is suitable for coarse phase
analysis but not millisecond-scale cross-process latency comparisons.

This recipe intentionally requires one node. A multi-node variant needs a
collector on every node and synchronized clocks.

### 4b. NVIDIA Nsight Compute (`ncu`)

Use Nsight Systems first to find a kernel that materially contributes to the
step. Nsight Compute replays selected kernels to collect hardware counters, so
its timings do not represent normal training throughput. `ncu` runs as a
standalone CLI; it has no `global_profiler.tool` backend.

The SD3.5 Medium example profiles the legacy `main_diffusion` actor on rank 0
of a one-node run. It offers an Nsight Systems mode and an Nsight Compute mode;
the latter limits collection to the `actor_update` NVTX range and one matching
kernel launch:

```bash
# Nsight Systems timeline; reports are written under Ray's nsight log directory.
PROFILE_TOOL=nsys bash examples/flowgrpo_trainer/sd35/profile_sd35_medium_ocr_lora_nsight.sh

# Nsight Compute counters; replace the placeholder with a compute-kernel regex from Systems.
PROFILE_TOOL=ncu NCU_KERNEL_REGEX='.*<kernel-name-from-nsys>.*' bash examples/flowgrpo_trainer/sd35/profile_sd35_medium_ocr_lora_nsight.sh
```

The example needs the SD3.5 OCR train and validation datasets used by the base
recipe, a single node with three CUDA GPUs, and `nvtx` in the Python environment.
Install `nsys` on every Ray node for the Systems run and `ncu` on the single
training host for the Compute run. For `ncu`, the report is written to
`outputs/profile_sd35_nsight/sd35_medium_actor.ncu-rep` and opens with
`ncu-ui`.

In `ncu` mode, `global_profiler.tool=torch` schedules the selected training
step without starting an Nsight Systems session. The actor's per-role profiler
uses its `nsys` annotations to mark the CUDA profiler window and NVTX range;
the `ncu` CLI wraps the local Ray process tree and collects the selected
kernel. The `actor_update` marker is an NVTX start/end range.
`NCU_KERNEL_REGEX` is required; set it to one compute kernel identified in the
Systems report. Keep the launch count small. Nsight Compute's replay can slow
down or stall distributed work. The example is single-node and actor-only.
Rollout servers are separate processes; see
[recipe 5](#5-rollout-servers-vllm-omni) to profile their generation path.

For CLI details, see NVIDIA's
[Nsight Systems user guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)
and [Nsight Compute CLI guide](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html).

### 5. Rollout servers (vLLM-Omni)

Generation runs in vLLM-Omni server processes, so it needs its own profiler,
driven by `actor_rollout_ref.rollout.profiler`. The trainer starts/stops it
around the generation phase of each step in `global_profiler.steps`, and the
servers record through vLLM's built-in torch profiler (`discrete=True` is
required — with `False` the server silently skips profiling and writes no
trace):

```bash
global_profiler.tool=torch \
global_profiler.steps=[1] \
actor_rollout_ref.rollout.profiler.enable=True \
actor_rollout_ref.rollout.profiler.ranks=[0] \
actor_rollout_ref.rollout.profiler.tool=torch \
actor_rollout_ref.rollout.profiler.tool_config.torch.contents=[cpu,cuda] \
actor_rollout_ref.rollout.profiler.tool_config.torch.discrete=True
```

`ranks` selects global ranks within the rollout workers; the owning replicas
collect traces. Each profiled replica writes its trace to
`{save_path}/agent_loop_rollout_replica_{replica_rank}` (named by the replica
index, not the selected global rank), next to the actor traces.
For diffusion V1 rollout collection, keep
`global_profiler.profile_continuous_steps=False`. V1 rejects continuous-step profiling
when rollout profiling is enabled and profiling steps are configured;
actor-only continuous profiling remains allowed. In `separate_async`, select ranks
belonging to the standalone rollout replicas according to the actual worker
layout, rather than using replica indices or physical device IDs.
Combine with recipe 1 to capture the actor train phase and the rollout in the
same step.

In diffusion V1 `colocate_async`, rollout profiling ends at the handoff to the
actor. The actor profiling window stays open through weight synchronization
and the rollout handoff back. For controller-side timing, use Nsight Systems
with NVTX tracing and inspect `colocate_weight_sync`, `colocate_resume`, and
`colocate_route_open` in the controller report. The rollout trace does not
contain these controller ranges.

### 6. Reward-model servers

When `reward.reward_model.enable=True`, the reward model runs in its own
vLLM server processes — the same server stack as recipe 5, driven by
`reward.reward_model.rollout.profiler`:

```bash
global_profiler.tool=torch \
global_profiler.steps=[1] \
reward.reward_model.rollout.profiler.enable=True \
reward.reward_model.rollout.profiler.ranks=[0] \
reward.reward_model.rollout.profiler.tool=torch \
reward.reward_model.rollout.profiler.tool_config.torch.contents=[cpu,cuda] \
reward.reward_model.rollout.profiler.tool_config.torch.discrete=True
```

The trainer starts/stops it around the phase where the servers actually
score: the generation phase when reward computation streams with the rollout
(`reward.reward_model.enable_resource_pool=True`), or the reward phase in
colocate mode. Each profiled replica writes to
`{save_path}/reward_model/agent_loop_rollout_replica_{replica_rank}`,
keeping reward traces apart from the actor rollout ones.

### 7. Ascend NPU profiling (`npu`)

NPU profiling supports diffusion training through `main_diffusion` or
`main_diffusion_v1`, and Omni training through `main_omni` with PPO V1. You can collect actor training
and rollout inference traces in the same run, or enable either role separately.
Set `global_profiler.tool=npu` and configure each role under
`actor_rollout_ref.{actor,rollout}.profiler`.

#### Before you start

- Set up the [NPU environment](../start/install_npu.md) and the training data.
- Install `torch-npu>=2.10.0.post6` with a compatible PyTorch and CANN environment.
  Start with `contents='[npu,cpu]'` and add `module` or `stack` as needed;
  rollout collection options also depend on the inference backend.

Diffusion V1 (`trainer.use_v1=True`) supports `sync` and `separate_async`.
Use the same per-role options below, with the device-selection constraints
for your training mode.

#### Collect actor and rollout traces

Choose a launcher for your model. The same profiling overrides work with both
of these NPU examples:

| Training workload | Launcher |
| --- | --- |
| Qwen-Image FlowGRPO LoRA | `examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_npu.sh` |
| Qwen3-Omni GSPO on AVQA | `examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_avqa_v1.sh` |

Set `RECIPE` to your launcher and select training steps 1 and 2:

```bash
RECIPE=examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_npu.sh
bash "$RECIPE" \
    global_profiler.tool=npu \
    global_profiler.steps='[1,2]' \
    global_profiler.profile_continuous_steps=False \
    global_profiler.save_path=./outputs/profile \
    actor_rollout_ref.actor.profiler.enable=True \
    actor_rollout_ref.actor.profiler.tool=npu \
    actor_rollout_ref.actor.profiler.ranks='[0]' \
    actor_rollout_ref.actor.profiler.tool_config.npu.contents='[npu,cpu]' \
    actor_rollout_ref.actor.profiler.tool_config.npu.level=level0 \
    actor_rollout_ref.actor.profiler.tool_config.npu.analysis=True \
    actor_rollout_ref.actor.profiler.tool_config.npu.discrete=True \
    actor_rollout_ref.rollout.profiler.enable=True \
    actor_rollout_ref.rollout.profiler.tool=npu \
    actor_rollout_ref.rollout.profiler.ranks='[0]' \
    actor_rollout_ref.rollout.profiler.tool_config.npu.contents='[npu,cpu]' \
    actor_rollout_ref.rollout.profiler.tool_config.npu.discrete=True
```

The example selects actor rank 0 and the rollout replica that owns global rank 0.
A tensor-parallel rollout engine collects across its whole replica. Profiling
output is saved under `./outputs/profile`, with rollout output in a
`agent_loop_rollout_replica_{replica_rank}` subdirectory. To collect all ranks, set
`all_ranks=True` separately for each role. Profiling is disabled by default;
select the global steps and explicitly enable each role to collect traces.
These fields already exist, so use plain `key=value` overrides without a `+` prefix.

Engine-side NPU rollout profiling requires
`rollout.profiler.tool_config.npu.discrete=True` regardless of the trainer.
The example also sets actor `discrete=True` to collect individual training
stages. Actor-only collection can use either `discrete` value where supported
by the backend.

For diffusion V1 (`sync` and `separate_async`), rollout profiling additionally
requires `global_profiler.profile_continuous_steps=False`. The V1 entrypoint
rejects continuous-step profiling when rollout profiling is enabled and
profiling steps are configured.

Concurrent NPU collectors must use disjoint physical devices. For diffusion
V1 `separate_async`, set `all_ranks=False` and select actor and standalone
rollout ranks accordingly. This also applies with
`trainer.v1.separate_async.hybrid_rollout.enable_switch=True`; lending actor
devices to hybrid rollout does not serialize collectors on the same device.
When switching is disabled, V1 does not profile the unused hybrid manager.

Set either role's `profiler.enable=False` to
collect only the other role. Reward-model profiling is configured separately
under `reward.reward_model.rollout.profiler` (recipe 6).

`actor_rollout_ref.rollout.profiler.ranks` contains global
ranks within the rollout workers, not replica IDs or physical device IDs.
For replica world size `W = TP * DP * PP * SP` — diffusion rollout multiplies
in `SP = ulysses_degree * ring_degree`, 1 otherwise — selecting rank `r`
selects replica `r // W`; collection may
include all devices of that replica. In diffusion V1 `separate_async`, with
`H` hybrid replicas preceding the
standalone replicas, standalone ranks begin at `H * W`. For example, eight
hybrid devices with `TP=2, DP=PP=1, SP=1` occupy ranks 0–7: actor rank `[0]` and
standalone rollout rank `[8]` select disjoint devices, provided the resource
pools are placed accordingly. Check actual replica placement; equal or unequal
rank numbers across roles alone do not prove physical-device overlap.

`all_ranks=true` remains usable when the participating collectors are physically
disjoint. Manual rank selection cannot make overlapping NPU collectors safe.
In asynchronous training with a replay buffer, profile steps denote trainer
time windows, not the policy version of buffered samples. Check trace contents
against the selected ranks and actual engine placement.

#### Collection options

The per-role `tool_config.npu` block also exposes the following options:

| Option | Values / behavior | Default |
| --- | --- | --- |
| `contents` | Collection options: `npu`, `cpu`, `memory`, `shapes`, `module`, `stack` | `[]` |
| `level` | `level_none`, `level0`, `level1`, `level2` | `level0` |
| `analysis` | Automatically parse the collected data | `True` |
| `discrete` | Separate databases per task when `True`; tasks in one training step share a database when `False` | `False` |
| `profile_token_start` / `profile_token_end` | Response-token collection bounds for Omni autoregressive decoding (end exclusive), where supported by the inference engine | `null` / `null` (full collection) |

`profile_token_start` and `profile_token_end` select response-token positions
during Omni autoregressive decoding in compatible rollout engines. They do not
select diffusion denoising steps or control the actor's forward/backward passes.

The table lists defaults for the shared diffusion/reward profiler config.
Omni actor/ref/rollout defaults come from upstream verl and can differ.

#### View the results

To inspect the collected Ascend traces, follow the upstream guide's
[visualization and offline parsing instructions](https://github.com/verl-project/verl/blob/main/docs/ascend_tutorial/en/dev_guide/performance/ascend_profiling.rst#visualization).
When automatic analysis is disabled, **parse the raw data offline before opening
it in MindStudio Insight**. Run the following Python code in your torch-npu
environment, replacing the example path with your actual `*_ascend_pt` trace
directory:

```python
import torch_npu

torch_npu.profiler.profiler.analyse(
    profiler_path="./outputs/profile/actor_update/worker_123_20260918_ascend_pt"
)
```

To parse multiple traces together, you can also pass their immediate parent
directory (for example, `./outputs/profile/actor_update`). The parser checks
that directory and its immediate children; it does not recursively search
all nested stage directories.

Repeat for other actor stages or rollout trace directories as needed, then open
the parsed results in MindStudio Insight. Rollout collection is performed by the inference
engine, so its parsing behavior and supported options can differ from the actor's;
the actor's `analysis=True` does not configure rollout parsing.

#### Further reading

- [verl NPU profiling examples](https://github.com/verl-project/verl/blob/2b4ed6826a39205838d0ca004bdd942334dbe4b6/examples/profile/README.md#npu-profiling)
  cover continuous and discrete collection. Their `PROFILE_*` environment
  variables apply to the upstream scripts; use the Hydra overrides above with
  VeRL-Omni launchers.
- [Ascend profiling guide](https://github.com/verl-project/verl/blob/main/docs/ascend_tutorial/en/dev_guide/performance/ascend_profiling.rst)
  explains collection levels, Agent Loop profiling, and trace analysis.

## Step-time regression profiler trigger

For Diffusion V1 (`sync`) and Omni V1 (`omni_sync`), add this override to
capture one step after a sustained slowdown. Async modes reject the trigger.

```bash
global_profiler.perf_profiler_trigger.enabled=true
```

The trigger uses `global_profiler.tool` and reuses each role's profiler settings,
including rank selection. The trainer fails at startup if no enabled profiler
matches the global tool and an active role.

| Role | Profiler configuration |
| --- | --- |
| Train, reference policy, and colocated Diffusion teacher | `actor_rollout_ref.actor.profiler` |
| Dedicated Diffusion teacher (`distillation.nnodes > 0`) | `actor_rollout_ref.ref.profiler` |
| Omni critic | `critic.profiler` |
| Rollout | `actor_rollout_ref.rollout.profiler` with `torch` or `npu` and `tool_config.<tool>.discrete=true` |

Roles that share a worker group share a capture. Rollout uses the backend's
replica selection. For `nsys`, configure nonempty `global_profiler.steps` so
Ray starts the workers under Nsight. An explicit Nsight capture range limit
counts static windows against the available ranges before a trigger can
schedule a capture.

After warmup, the trigger builds a rolling median from comparable normal steps.
Once the baseline has enough samples, a step counts as slow when it meets both
slowdown thresholds. Sustained slow steps request a capture of the next training
step. Slow samples stay out of the baseline, and a normal sample clears the slow
window. Static and triggered captures are excluded from comparison. If the next
step already has a static capture, its existing schedule takes precedence.
With the trigger enabled, `global_profiler.finish_hook_cmd` runs at most once
per fit: either when a worker profiling window closes and no later capture can
be scheduled, or on successful training exit if a worker window already closed
and no later capture ran.

To override a built-in default, append
`+global_profiler.perf_profiler_trigger.<key>=<value>` to the launcher.

| Key | Default | Purpose |
| --- | --- | --- |
| `warmup_steps` | `5` | Completed steps to skip at the start of each fit. |
| `baseline_window_size` | `10` | Maximum samples in the rolling median. |
| `min_baseline_steps` | `5` | Minimum samples needed before checking for slow steps. |
| `sustained_steps` | `3` | Consecutive slow steps needed to request a capture. |
| `min_slowdown_ratio` | `1.25` | Minimum ratio of step time to the baseline median. |
| `min_slowdown_s` | `0.5` | Minimum increase over the baseline median, in seconds. |
| `cooldown_steps` | `20` | Minimum training steps between trigger decisions. |
| `max_triggers_per_run` | `3` | Maximum triggered captures per fit. |
| `step_metric` | `timing_s/step` | Timing metric to compare. |
| `require_in_scope_phase` | `true` | Reject slowdowns dominated by post-step phases. |

Both trainers compare batch size and rollouts per prompt. Diffusion also tracks
trainer type, observed image count, resolution, frame count, and denoising steps.
Omni tracks prompt and response length limits and the parameter sync interval.
A change resets the comparison windows. Checkpoint, validation, and rollout
failure refill steps, missing or invalid step timing, and a changed
fingerprint each produce an insufficient-evidence result. `timing_s/step`
includes checkpoint and weight-sync work. Rollout collection can end at sampling.
Omni counts value estimation, critic updates, and self-teacher scoring as
in-step phases.
By default, the trigger declines a capture when the selected metric measures
a post-step phase or when the summed positive checkpoint, weight-sync, and
validation deltas exceed the summed positive in-step phase deltas. Each phase
delta compares the median of the available samples in the two windows.

After a capture, the trainer logs a compact report and writes
`perf_trigger_step_<step>.json` under `global_profiler.save_path` when set.
The report records the trigger reason and steps, timing windows and
medians, slowdown ratio and seconds, workload fingerprint, five largest
positive phase deltas, capture-step timing, and trace scope with roles, ranks,
and backend output directories. Reports also surface capture and slowdown
scalars under `perf_trigger/*` in the training logger.

## Lightweight profiling recipe

Profiling a full FlowGRPO step produces a large trace that is slow to open.
The SD3.5-Medium V1 launcher below profiles lightweight FlowGRPO OCR steps —
4 prompts, 2 rollouts per prompt, 4 denoising steps, and 256px images — after
a warmup: it runs 5 training steps, leaves steps 1-2 unprofiled as warmup, and
records only steps 3 and 4. It reuses
the existing V1 sync recipe and collects actor rank 0 and rollout rank 0 using
PyTorch. It needs two actor/rollout GPUs and one OCR reward-model GPU; reward
inference still runs, but this launcher does not collect reward-model traces.

Run from the repository root in an installed CUDA training environment. Prepare
the OCR parquet files with
`examples/flowgrpo_trainer/data_process/sd3_ocr.py` and obtain access to
`stabilityai/stable-diffusion-3.5-medium` (or set `MODEL_PATH` to a local copy).
`OCR_WORKSPACE` points to the directory containing
`data/ocr/sd3/{train,test}.parquet`. It defaults to `WORKSPACE`, then `$HOME`.

```bash
OCR_WORKSPACE=/path/to/workspace \
PROFILE_DIR=./outputs/profile_sd35_v1 \
bash examples/flowgrpo_trainer/sd35/profile_sd35_medium_ocr_lora_v1.sh
```

Traces are written under `PROFILE_DIR` (default `./outputs/profile_sd35_v1`);
each recorded step writes its own trace. Open an actor Chrome trace in Perfetto
or `chrome://tracing`; it should contain
`actor_update` and `mini_batch0`/`mini_batch1` ranges. Rollout traces come from
the inference engine in separate processes. Check that both actor and rollout
artifacts contain CPU/CUDA events. A successful training exit alone does not
establish that a trace was collected.

Hydra overrides passed after the script name take precedence. For a single
cold sample, use `trainer.total_training_steps=1 'global_profiler.steps=[1]'`.
For actor-only collection, use `actor_rollout_ref.rollout.profiler.enable=False`.

### Selecting update mini-batches

By default the actor trace contains the whole selected RL step. To collect only
the second update mini-batch while keeping each log-prob stage in its own trace:

```bash
bash examples/flowgrpo_trainer/sd35/profile_sd35_medium_ocr_lora_v1.sh \
    actor_rollout_ref.actor.profiler.tool_config.torch.discrete=True \
    '+actor_rollout_ref.actor.profiler.tool_config.torch.schedule={_target_:verl.utils.profiler.config.TorchProfilerScheduleConfig,skip_first:1,wait:0,warmup:0,active:1,repeat:1}'
```

The schedule advances once per update mini-batch, including across PPO epochs.
The lightweight defaults have two mini-batches per update. The `+` appends the
optional schedule block; the other profiler keys are already declared. With
`discrete=False`, skipping early mini-batches also drops earlier log-prob stages
from the shared trace. Schedules never select diffusion denoising timesteps.

The launcher's `trainer.*` overrides are intentional: the run's last step force-triggers
checkpoint saving and validation when `save_freq`/`test_freq` > 0, and a
leftover checkpoint auto-resumes past the profiled step, silently skipping
profiling.

### Adapting to other recipes

The `trainer.*`, `global_profiler.*` and `*.profiler.*` overrides above work
unchanged for any recipe. Re-derive the footprint overrides from the
recipe's own values, minding two couplings:

- **Denoising steps vs. SDE window**: a window reaching past the last
  denoising step produces ragged per-sample tensors and fails rollout
  post-processing, and the final step is not a training timestep. Pin
  `sde_window_range=[0,<num_inference_steps - 1>]` and keep
  `num_inference_steps > sde_window_size` (the SD3.5 recipe's window —
  size 3, range `[0,5]` — assumes 10 steps).
- **Batch vs. micro batch**: the diffusion engine chunks batches statically,
  so the per-GPU sample count (`train_batch_size * rollout.n / num actor
  GPUs`) must stay divisible by each micro batch size. The SD3.5 recipe's
  micro batch of 8 assumes 32 samples per GPU; the lightweight footprint
  leaves 4, hence 2.

## Implementation notes

* Workers are wrapped with `verl.utils.profiler.DistProfilerExtension`, which
  exposes `start_profile`/`stop_profile` Ray methods. The diffusion trainer
  invokes them around each profiled step, mirroring
  [`verl/trainer/ppo/v1/trainer_base.py`](https://github.com/verl-project/verl/blob/f4fb2b63fd00af9bf4c9f584c336436e3cdbc72c/verl/trainer/ppo/v1/trainer_base.py#L1516-L1580).
  The nested actor/reference training workers receive the typed per-role profiler
  config. Actor updates label and advance each mini-batch following the pinned
  `verl/workers/engine_workers.py`, so PyTorch schedules can sub-sample updates.
* `global_profiler.profile_continuous_steps=True` keeps one profiling window
  open across consecutive steps in `global_profiler.steps`, which is helpful
  for analysing inter-step behaviour. Diffusion V1 closes the window at the
  final training step even if the configured range extends beyond the
  training limit. Use continuous windows for training-worker collection with
  rollout profiling disabled, and non-continuous windows when collecting
  rollout traces.
* In the legacy diffusion trainer, for the rollout servers, the trainer calls
  `llm_server_manager.start_profile()`/`stop_profile()` around the generation
  phase of profiled steps; the servers record through vLLM's built-in torch
  profiler (recipe 5). The reward-model servers are driven the same way
  through `verl_omni.reward_loop.OmniRewardLoopManager` (recipe 6).
* `relocate_results` and `finish_hook_*` are forwarded to upstream workers.
  In diffusion V1, a training-worker finish command runs when closing the
  window containing the last selected step within the training limit. For
  example, `steps=[1,100]` with four training steps runs the command at step 1.
  Rollout-only collection does not run a training-worker finish hook.
* If profiling startup or training fails, diffusion V1 attempts to stop all
  active targets, including a target that raised during startup. Cleanup does
  not run finish commands or replace the original exception. During normal
  window closure, all remaining stop calls are attempted before the first
  stop error is reported.

## Further reading

* Upstream PyTorch profiler guide:
  [`docs/perf/torch_profiling.md` in verl](https://github.com/verl-project/verl/blob/main/docs/perf/torch_profiling.md)
* Upstream Nsight guide:
  [`docs/perf/nsight_profiling.md` in verl](https://github.com/verl-project/verl/blob/main/docs/perf/nsight_profiling.md)
