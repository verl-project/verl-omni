# Experimental FSDP2 reward model design

Last updated: 12/18/2026.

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
Reserve `cpus_per_worker` CPUs per rank (default 1). No reward GPU pool is needed.
The trainer itself still needs its usual resources.

The checkpoint must remain immutable across load/unload cycles. Both deadlines must be finite and positive.
The diffusion entrypoint rejects unsupported placement, executor and trainer settings before selecting the V1 or
legacy trainer and before allocating actors.

## Execution and ownership

```mermaid
flowchart LR
    dispatcher[Named reward dispatcher] --> owner[Deployment owner]
    owner --> facade[CPU scoring facade]
    facade --> rank0[FSDP2 rank 0]
    facade --> rank1[FSDP2 rank 1]
```

The facade presents one logical scoring worker to the existing dispatcher. It serializes complete batches across
the rank pair, so both ranks enter the same collective sequence. Each rank executes the same preprocessed inputs;
only rank zero publishes raw features. Existing reward functions retain score calculation and weighting.

The rank adapter uses the existing FSDP2 loading utilities and DTensor parameters. CLIP feature methods run inside
one managed forward boundary; root parameters are explicitly reshared after inference. Wake reloads the immutable
checkpoint. Sleep waits for accepted scoring to finish, then releases weights on both ranks.

The deployment owner retains rank handles and records the facade before its readiness RPC. This lets construction
rollback terminate actors even when the facade constructor or readiness check fails.

## Failure and shutdown contract

A rank error, timeout, partial submission or facade failure invalidates the whole deployment. Cleanup attempts every
facade and rank even if one termination fails. A definite actor-death response is required for success;
temporary unavailability and timeout remain cleanup failures. Primary and cleanup errors are preserved together.
Rank termination probes use Ray's built-in readiness RPC, which remains valid after process-group teardown.
The failed replica is not retried or reused.

Concurrent close callers wait for the same owned termination to settle and observe its retained error. Cancelling
a caller does not release accepted work early. Waiting for the termination lock runs outside the event loop.
Trainer finalization closes reward resources and the transfer queue on both success and failure.

## Validation

The CPU regressions in `tests/reward_loop/test_native_fsdp_integration_on_cpu.py` cover configuration,
construction rollback, cancellation and shutdown without starting Ray or loading model weights.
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
