(multi_node_training)=
# Multi-Node Training

Last updated: 12/24/2026

Scale FlowGRPO (diffusion) and Qwen3-Omni (omni) training across multiple nodes
on NVIDIA GPUs or Huawei Ascend NPUs. Both V1 trainers — `verl_omni.trainer.main_diffusion_v1`
for diffusion models and `verl_omni.trainer.main_omni` for omni models — read the
same topology keys (`trainer.nnodes`, `trainer.n_gpus_per_node`), so the guide is
shared. Worked examples use the Qwen-Image OCR FlowGRPO recipe and the
Qwen3-Omni Thinker recipe.

## What changes and what stays the same

| What changes | What stays the same |
|---|---|
| Global batch size (scaled by total devices) | Per-device micro-batch size |
| Number of placement groups (`trainer.nnodes`) | One placement group per node, packed on that node |
| Rollout and reward worker counts | Algorithm, model and LoRA configuration |
| FSDP shard boundary (`fsdp_size`) | Optimizer settings |
| Interconnect (NCCL/InfiniBand on GPU, HCCL/RoCE on NPU) | Per-node attention and rollout settings |

### Architecture: where components land

```text
Node 0                                          Node 1
┌─────────────────────────────────────────┐   ┌─────────────────────────────────────────┐
│ global pool: N devices (actor + rollout) │   │ global pool: N devices (actor + rollout) │
│ FSDP shard group: N devices (fsdp_size=N)│   │ FSDP shard group: N devices (fsdp_size=N)│
└─────────────────────────────────────────┘   └─────────────────────────────────────────┘
                    ▲                                            ▲
                    └──────────────── Ray cluster ───────────────┘
                          shared filesystem for data, weights, checkpoints
```

With `trainer.nnodes=2` and `trainer.n_gpus_per_node=N`, the global pool is
`[N, N]`: one Ray placement group of `N` single-device bundles per node
(`STRICT_PACK`, no cross-node bundle), so setting `n_gpus_per_node` to the
node's device count fills each node and forces the actor collectives across
nodes. `fsdp_size=N` turns FSDP into HSDP: parameters are sharded within a node
and replicated across nodes.

## Prerequisites

- Two or more nodes with the same device count, connected by a high-speed
  fabric (InfiniBand/RoCE on GPU, HCCS/RoCE on Ascend), with identical software
  stacks (Python, drivers, pip packages) and a shared filesystem for datasets,
  model weights and checkpoints.
- On NPU, the CANN toolkit and ATB libraries are installed and sourced on every
  node; see {doc}`install_npu`.
- A single-node run that works first. On GPU the single-node Qwen-Image V1
  baseline is `examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_v1.sh`
  (the {doc}`flowgrpo_quickstart` trains SD3.5 on three GPUs, a different
  recipe). On NPU, `examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_npu.sh`
  still targets the deprecated v0 trainer; the V1 NPU path is the launcher
  `tests/special_e2e/run_flowgrpo_qwen_image_v1_npu.sh`.
- A Ray cluster spanning the nodes (next section).

## Bring up the Ray cluster

Start the head node once:

```bash
ray start --head --num-gpus=$GPUS_PER_NODE \
  --node-ip-address=$MASTER_IP \
  --dashboard-host=0.0.0.0
```

Join every worker node:

```bash
ray start --address=$MASTER_IP:6379 --num-gpus=$GPUS_PER_NODE
```

`$MASTER_IP` is the head node's reachable address and `$GPUS_PER_NODE` the
device count of the node; `ray status` lists every node and its devices. On
Ascend, Ray auto-detects the `NPU` resource from `/dev/davinci*` (the resource
name is `NPU`, not `GPU`); pass `--resources='{"NPU": 16}'` when auto-detection
is unavailable.

The V1 trainers call `ray.init(**ray_kwargs.ray_init)` with no default address,
so a driver launched on the head node attaches to the local cluster
(`/tmp/ray/ray_current_cluster`), and a driver on any node attaches when
`RAY_ADDRESS=<head-ip>:6379` (or `RAY_ADDRESS=auto`) is set. Do not pass
`+ray_kwargs.ray_init.address=local` in a multi-node run: it always starts a new
single-node cluster. `trainer.ray_master_port_range=[LO,HI]` slices one port
window per worker group for `torch.distributed` rendezvous; leave it unset
unless several jobs share one host. Tear the cluster down with `ray stop` on
every node.

## Trainer topology (V1)

Both V1 entrypoints read `trainer.nnodes` and `trainer.n_gpus_per_node` and
reserve `[n_gpus_per_node] * nnodes` devices. A two-node Qwen-Image run, 16
devices per node:

```bash
python3 -m verl_omni.trainer.main_diffusion_v1 \
    ... \
    trainer.nnodes=2 \
    trainer.n_gpus_per_node=16 \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=16
```

For `main_omni`, the same pair applies. The Qwen3-Omni Thinker NExT-QA launcher
`examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_npu_nextqa_v1.sh`
parameterizes `NNODES`, `N_GPUS_PER_NODE` and `ROLLOUT_TP`.

Reward pools follow the same node shape and are sized independently when the
reward model owns a separate pool
(`reward.reward_model.enable_resource_pool=true`): set
`reward.reward_model.nnodes` and `reward.reward_model.n_gpus_per_node`.
Named reward models use `+reward.models.<name>.nnodes` and `.n_gpus_per_node`.
With `reward.reward_model.enable_resource_pool=false` the reward roles join the
global pool (`reward.reward_model.nnodes` / `.n_gpus_per_node` are set from the
trainer's topology) and named reward models split that global pool;
`enable_resource_pool=true` creates the separate parent pool sized by
`reward.reward_model.nnodes` / `.n_gpus_per_node`. Named reward streaming
(`+reward.models.<name>.*`) requires the separate pool.

## Batch sizing across nodes

Keep the per-device work constant and scale the batch by the device ratio:
`train_batch_size` and `ppo_mini_batch_size` grow with `TOTAL_DEVICES /
SINGLE_NODE_DEVICES`. The actor asserts `ppo_mini_batch_size * rollout.n %
actor_dp == 0`. The V1 sync trainer pads the batch to
`lcm(dp, ppo_mini_batch_size * rollout.n)`; `separate_async` requires
`len(data) == ppo_mini_batch_size * rollout.n` exactly and divisible by the
actor DP size. See `docs/algo/flowgrpo.md` for the relationship between
`train_batch_size`, `ppo_mini_batch_size`, `ppo_micro_batch_size_per_gpu` and
`rollout.n`.

For Qwen3-Omni Thinker GSPO (FSDP2, no tensor parallel) the actor data-parallel
size equals the total device count, so the engine worker checks
`ppo_mini_batch_size * rollout.n % dp == 0` against the total device count.
With `rollout.n=2`, `ppo_mini_batch_size = dp / 2` divides evenly for any even
device count. The 2-node CI smoke keeps `train_batch_size =
ppo_mini_batch_size = 16` (per-node `NPUS_PER_NODE`) with `nnodes=2`, giving
`16 * 2 = 32 = dp`.

## Rollout and reward workers

A rollout replica spans `TP * DP * PP` devices. With the vLLM-Omni rollout and
sequence-parallel size 1, a replica must fit on one node
(`actor_rollout_ref.rollout.tensor_model_parallel_size * data_parallel_size *
pipeline_model_parallel_size <= n_gpus_per_node`): the headless path a
cross-node replica would need raises `NotImplementedError`, and the replica's
engine rendezvous is pinned to `127.0.0.1`. Replicas =
`TOTAL_DEVICES / (TP * DP * PP)`.

`actor_rollout_ref.rollout.agent.num_workers` counts AgentLoopWorker clients,
not replicas, and `reward.num_workers` counts reward-loop workers (at most the
reward pool's bundle count). The v0 reference script sizes both as
`TOTAL_DEVICES / <role>_TP` (rollout clients for `ROLLOUT_TP=1`; reward workers
for `REWARD_TP=4`); the 2-node CI smoke sets both to `2` (`NNODES`) with
32 devices and 16-device actor and reward pools.

## FSDP configuration

| Knob | Value | Where it applies | Effect |
|---|---|---|---|
| `fsdp_config.fsdp_size` | `$DEVICES_PER_NODE` | FSDP1 and FSDP2 | `(nnodes, devices_per_node)` HSDP mesh: shard within a node, replicate across nodes; `-1` gives one flat shard across the cluster |
| `fsdp_config.param_offload` / `optimizer_offload` | `True` | both strategies; under FSDP2 only while `offload_policy` is false | Offload parameters / optimizer state to CPU when idle |
| `fsdp_config.model_dtype` | `bfloat16` | both strategies | Dtype used when building/loading the sharded module |
| `fsdp_config.reshard_after_forward` | `False` | FSDP2 in the diffusion engine; both strategies in the omni engine | Keep full parameters after the forward pass |
| `fsdp_config.offload_policy` | `True` | FSDP2 | `CPUOffloadPolicy`; supersedes `param_offload` / `optimizer_offload` |

The diffusion actor defaults to `actor_rollout_ref.actor.strategy=fsdp`
(FSDP1); set `strategy=fsdp2` for the FSDP2 branch, as the Qwen3-Omni NPU smoke
launcher does. `actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size`
divides the DP used by the batch checks.

## Attention backend

Actor and rollout attention backends are a validated pair. The GPU default is
`actor_rollout_ref.model.attn_backend=_flash_3_varlen_hub` (it requires the
`kernels` package) paired with
`actor_rollout_ref.rollout.rollout_attn_backend=FLASH_ATTN_3_HUB`. NPU recipes
override both: `actor_rollout_ref.model.attn_backend=_native_npu` (or `native`)
with `actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA`; see
{doc}`install_npu`.

## Ascend NPU notes

NPU multi-node runs use HCCL over the nodes' RoCE/HCCS fabric. Ray workers
inherit the environment of the `ray start` process on their node plus
`ray_kwargs.ray_init.runtime_env.env_vars`, not the driver shell, so export
these on every node before `ray start` and pass them to workers with
`++ray_kwargs.ray_init.runtime_env.env_vars.<KEY>=<value>`:

- `RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1` with
  `ASCEND_RT_VISIBLE_DEVICES=0..<devices-1>` on every node; verl then sets each
  worker's `LOCAL_RANK` from Ray's NPU index.
- `HCCL_INTER_HCCS_DISABLE=TRUE` for inter-node RoCE, with
  `HCCL_OP_EXPANSION_MODE` unset, explicit `HCCL_HOST_SOCKET_PORT_RANGE` /
  `HCCL_NPU_SOCKET_PORT_RANGE` and `HCCL_CONNECT_TIMEOUT` /
  `HCCL_EXEC_TIMEOUT`.
- `VLLM_ASCEND_ENABLE_NZ=0`: vllm-ascend wake-up rejects NZ weights in RL.
- Node-local compile caches (`TORCH_EXTENSIONS_DIR`, `TRITON_CACHE_DIR`,
  `ASCEND_CACHE_PATH`, `ACL_OP_COMPILER_CACHE_DIR`, `HF_HOME`) when the default
  cache directory is shared across nodes.

## Multi-node smoke in CI

The 2-node NPU reference is the CI smoke:

- Workflow `.github/workflows/npu_multinode_smoke.yml`. Triggers: nightly
  schedule (`0 18 * * *`), manual dispatch, or the `ci-npu-multinode` label on
  a pull request.
- The GitHub job runs on the zero-NPU submitter pool
  `linux-aarch64-a3-800i-omni-0` with image
  `swr.cn-north-4.myhuaweicloud.com/mindspeed/pr-verl-omni-a3:v011-vllm033-omni033`,
  stages the checkout under the shared `/root/.cache/verl_ci/verl-omni`, and
  submits a RayJob through `tests/npu_smoke/multinode/submit_and_wait_rayjob.sh`
  with two 16-NPU worker pods and a zero-NPU head pod.
- In the head pod, `tests/npu_smoke/multinode/run_multinode_testing.sh` installs
  the checkout on every pod and runs
  `tests/special_e2e/run_npu_multinode_smoke.sh`. The launcher checks the
  topology (`preflight_npu_multinode.py`: two worker nodes with 16 free NPUs
  each, shared-filesystem visibility, expected worker env), runs both smokes,
  and proves the actor workers span both nodes (`actor_placement_probe.py`).
- Overrides appended to the single-node launchers:
  - Qwen3-Omni: `++trainer.nnodes=2` and
    `++actor_rollout_ref.actor.fsdp_config.fsdp_size=16`.
  - Qwen-Image: `++trainer.nnodes=2`, `++reward.reward_model.nnodes=2`,
    `++reward.models.ocr.nnodes=2`, `reward.num_workers=2`,
    `actor_rollout_ref.rollout.agent.num_workers=2` and
    `++actor_rollout_ref.actor.fsdp_config.fsdp_size=8`.

## Legacy v0 (deprecated)

`verl_omni.trainer.main_diffusion` (v0) still runs multi-node and emits a
`DeprecationWarning`; the reference script
`examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_multi_node.sh`
pins `trainer.use_v1=false` and scales the single-node v0 baseline
`run_qwen_image_ocr_lora.sh`, which is itself marked deprecated. It uses the
same topology keys (`NNODES`, `GPUS_PER_NODE`, `trainer.nnodes`,
`trainer.n_gpus_per_node`, `fsdp_size=$GPUS_PER_NODE`,
`actor_rollout_ref.rollout.tensor_model_parallel_size`,
`reward.reward_model.rollout.tensor_model_parallel_size`, `reward.num_workers`,
`actor_rollout_ref.rollout.agent.num_workers`) with the legacy single reward
model (`reward.reward_model.enable=True`, colocated in the global pool). It
runs FSDP1, so `reshard_after_forward` and `offload_policy` do not apply, and
its `_flash_3_varlen_hub` attention backend is CUDA-only. Prefer the V1 trainer
above for new multi-node recipes.

```{literalinclude} ../../examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_multi_node.sh
:language: bash
:caption: examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_multi_node.sh
```

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `NNODES` | `2` in the v0 multi-node script; `1` in the Qwen3-Omni NExT-QA launcher | Total number of nodes |
| `GPUS_PER_NODE` | `4` in the v0 multi-node script; the Qwen3-Omni NExT-QA launcher uses `N_GPUS_PER_NODE=16` | Devices per node |
| `WORKSPACE` | `$HOME` | Shared directory for the dataset parquet files (the V1 and v0 Qwen-Image launchers) |
| `RAY_ADDRESS` | unset | Ray cluster address; `auto` attaches the driver to the cluster started with `ray start` |
| `RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES` | `1` in NPU launchers | Keep the visible-device list and map `LOCAL_RANK` from Ray's NPU index |
| `HCCL_INTER_HCCS_DISABLE` | `TRUE` in the NPU multi-node launcher | Use inter-node RoCE for HCCL |
