# Experimental FSDP2 reward model design

Last updated: 12/24/2026.

This design document is for developers maintaining reward execution, placement and lifecycle management.
FSDP2 reward-model support is experimental; its current scope and lifecycle guarantees are described below.
It explains how a frozen reward model spans two ranks within the existing named native reward interface.
For scorer configuration and the inference/scoring contract, see [Named Reward Models](../algo/named_reward_models.md).

## Supported deployment

Frozen PickScore and CLIPScore use float32 inference with synchronous V1 diffusion training,
one scoring facade per replica and required reward terms. GPU ranks require a dedicated single-node reward pool.
Streaming, shared-GPU phase scheduling and trainable reward parameters are separate integrations.

`placement.replica_groups: [[0, 1]]` selects one logical replica with two ordered ranks in the parent reward pool.
For two replicas, set `n_gpus_per_node: 4` and `replica_groups: [[3, 1], [0, 2]]`. Each pair runs an independent
process group. All indices must be distinct across groups. The dispatcher restores sample order across replicas.
Flat `placement.devices` continues to select complete model replicas.
An omitted or null `fsdp` uses default deadlines for replica groups and leaves flat placement unchanged.

```yaml
trainer:
  use_v1: true
  v1:
    trainer_mode: sync
reward:
  num_workers: 1
  reward_model:
    enable: false
    enable_resource_pool: true
    nnodes: 1
    n_gpus_per_node: 2
  reward_manager:
    name: MultiVisualRewardManager
  models:
    pickscore:
      backend: native
      offload: true
      model_path: /path/to/PickScore_v1
      placement:
        replica_groups: [[0, 1]]
      executor:
        model: verl_omni.utils.reward_score.pickscore_reward:PickScoreNativeModel
        kwargs:
          processor_path: /path/to/clip_processor
      fsdp:
        timeout: 120
        collective_timeout: 30
  reward_functions:
    pickscore:
      path: pkg://verl_omni.utils.reward_score.pickscore_reward
      name: compute_score_pickscore_native
      required: true
```

For CLIPScore, use the CLIP checkpoint as `model_path` and set `executor.model` to
`verl_omni.utils.reward_score.scorers.clipscore:CLIPScoreScorer`. Use
`pkg://verl_omni.utils.reward_score.scorers.clipscore` and `compute_score_clipscore_batched` for the required term.
The processor defaults to the checkpoint directory. The existing scorer batches requests and applies
`scale_factor * max(cosine, 0)`, with a default scale of 2.5.

For CPU reward inference, set `placement.resource: cpu`, keep `replica_groups` and omit `num_replicas`.
Each pair starts two Gloo ranks on the controller node. The integers label ranks and do not pin CPU cores.
Each CPU replica reserves `cpus_per_worker` logical CPUs per rank (default 1) and one CPU for preprocessing and
scoring on the controller node. Two replicas with `cpus_per_worker: 2` need ten Ray CPUs for rewards.
The V1 controller reserves one more CPU on that node. Also budget for the CPUs reserved there by
TransferQueue and the actor and rollout placement groups. Ray CPUs reserved by a placement group are
unavailable to reward workers even while the group is idle. Startup checks the CPUs currently available
on the controller node before launching any reward worker. For mixed rewards, shared scoring workers must
become ready within the FSDP startup timeout. Startup failure also releases any shared workers already created.
No reward GPU pool is needed.

The checkpoint must remain immutable across load/unload cycles. Both deadlines must be finite and positive.
The diffusion entrypoint rejects unsupported placement, executor and trainer settings before selecting the V1 or
legacy trainer and before allocating actors.

## Execution and ownership

```mermaid
flowchart LR
    dispatcher[Named reward dispatcher] --> owner[Deployment owner]
    owner --> a[CPU scoring facade 0]
    owner --> b[CPU scoring facade 1]
    a --> a0[Replica 0, rank 0]
    a --> a1[Replica 0, rank 1]
    b --> b0[Replica 1, rank 0]
    b --> b1[Replica 1, rank 1]
```

Each replica has its own CPU scoring facade and two FSDP2 ranks. The dispatcher splits the batch across
replicas and restores the original sample order. Each facade serializes requests for its rank pair so both
ranks run the same collectives on the same inputs. Only rank zero in each pair returns raw features.
The reward functions compute and weight the scores.

The rank adapter uses the existing FSDP2 loading utilities and DTensor parameters. CLIP feature methods run inside
one managed forward boundary; root parameters are explicitly reshared after inference. Wake reloads the immutable
checkpoint. Sleep waits for accepted scoring to finish, then releases weights on both ranks.

The deployment owner tracks all ranks and registers each facade before checking its readiness.
If any replica fails to start, the owner shuts down all facades and ranks created so far.

## Failure and shutdown contract

Typed request errors, such as PickScore rejecting a multi-frame video or CLIPScore rejecting a non-text
prompt, fail the batch and leave the deployment open for later requests. A rank error, timeout, partial
submission or facade failure invalidates the whole deployment. When another replica rejects a request in the
same batch, dispatch surfaces the deployment failure and any associated cleanup error. Cleanup attempts every
facade and rank even if one termination fails. A definite actor-death response is required for success;
temporary unavailability and timeout remain cleanup failures. Primary and cleanup errors are preserved together.
Rank termination probes use Ray's built-in readiness RPC, which remains valid after process-group teardown.
The owner never retries a failed request or reuses any replica from the failed deployment.

Concurrent close callers wait for the same owned termination to settle and observe its retained error. Cancelling
a caller does not release accepted work early. Waiting for the termination lock runs outside the event loop.
Trainer finalization closes reward resources and the transfer queue on both success and failure.

## Validation

The CPU regressions in `tests/reward_loop/test_native_fsdp_integration_on_cpu.py` cover configuration,
construction rollback, cancellation and shutdown. Run the Ray startup test separately without model weights.

```bash
python -m pytest -q tests/reward_loop/test_cpu_native_reward_ray_on_cpu.py -k cpu_rank_startup
```

The opt-in `tests/reward_loop/test_native_fsdp.py` compares raw features and scores against an unsharded model,
checks reload and verifies cleanup after rank loss. Set `FSDP_CLIPSCORE_MODEL` to a local CLIP checkpoint,
or set both `FSDP_PICKSCORE_MODEL` and `FSDP_PICKSCORE_PROCESSOR`. Expose two or four GPUs and run
`python -m pytest tests/reward_loop/test_native_fsdp.py -k accelerator`. Hide GPUs and use `-k cpu` for two Gloo pairs.

The original PickScore training and fault-injection results are recorded in
[PR #855](https://github.com/verl-project/verl-omni/pull/855).

Run the CPU regressions from the repository root:

```bash
CUDA_VISIBLE_DEVICES='' "$PYTHON" -m pytest \
  tests/reward_loop/test_native_fsdp_integration_on_cpu.py -q --asyncio-mode=auto
```
