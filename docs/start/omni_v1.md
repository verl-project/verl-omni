# Omni V1 weight synchronization

Last updated: 12/24/2026

In a colocated Omni V1 run with FSDP2, `trainer.v1.trainer_mode=omni_sync`
and `actor_rollout_ref.model.lora.merge=True`, the actor merges the active
LoRA adapter into the base weights before sending full tensors to rollout.
Confirm that `resolve_lora_sync_plan` selects `SyncExport.MERGED` and the
transfer carries full weights (`peft_config=None`). There is no separate
adapter slot to inspect.

For adapter-only transfers, check which adapter the request activated.
For [separate async](../algo/separate_async_omni.md), check the publication
interval and the request's weight version before interpreting a step gap.

## Troubleshooting

### A rollout appears to use old LoRA weights after an update

Similar responses alone cannot tell you which weights a request used.
Compare the syncs immediately before and after a known update. Trace the
expected change to a fresh request without modifying the weights.

**Select the targets.** Check each requested layer and projection against
the active adapter's modules, resolved targets and exclusions. Record each
full module path and its exact exported key. Different towers can share a
layer number and projection suffix. Report ambiguous or missing targets
individually without substituting another layer.

If no targets were specified, identify the active targets and check all
their changed shards where practical. If sampling, report how many targets
and shards you checked out of the total and which regions remain unverified.
A passing sample cannot rule out a partial update.

**Compute the expected change.** Start from the unmerged actor weights
before entering any in-place merge context. For ordinary LoRA linear
layers, add each active adapter's `get_delta_weight` result to a copy
of the base weight in merge order. Match the exporter's precision, FSDP2
gather and cast order. Verify the merge rule for other layer types.

Compare the full logical shard on each tensor-parallel (TP) rank where
possible. If sampling, choose coordinates that change after rounding.
If the expected values for a target are identical after casting, its
freshness is inconclusive. Check the actor update and rounding.

**Trace the transfer.** Compare the independent expectation with the actor
export, then compare adjacent stages in the same run. At
`ActorRolloutRefWorker.update_weights`, tag the lazy export with the transfer
ID and `global_steps` when available. Match the exact key through receipt.
Pair transfers by endpoint and order when a step covers multiple syncs.
Record the shape, dtype, coordinates, replica, stage, worker and rank.
Copy samples before the buffers are reused.

| Stage | Where to read the weight | What to check at the first mismatch |
| --- | --- | --- |
| Actor | At the active `yield` in the iterator returned by `_merged_lora_stream` | Adapter snapshot, merge and cast |
| Sender | Before the bucket copy in `BucketedWeightSender.async_send_weights` | Post-export processing and buffer reuse |
| Receiver | In the `update_weights_from_ipc` bucket callback before loading | Transport and buffer lifetime |
| Loaded | Local parameter after reload and post-processing | Key mapping, fusion and sharding |
| Forward | Eager forward pre-hook on the module serving the request | Request routing or a later overwrite |

**Map the received tensor to each local shard.** Follow the active model's
`load_weights` from the exported key to the runtime parameter. Inspect its
`weight_loader` for each fused projection's local offset and width.
Check which rows or columns each TP rank owns and whether any heads
are replicated. Apply the same mapping to expected and received values.
If the layout or a conversion cannot be verified, mark that comparison
inconclusive. Flag non-finite values. For value-preserving mappings,
compare finite values byte for byte. Hashes must cover the same logical
region, dtype and element order.

**Match the request.** Use a fresh request after reload and before the next
sync. For autoregressive rollouts, record the step and request ID at
`ARStrategy.run_generation`. During the hooked forward call, use the runtime's
ID mapping to identify the request unambiguously among the entries in
`model_runner.input_batch.req_ids` on each relevant rank of the serving
replica. Skip warmups and remove hooks afterwards. If graph replay bypasses
the eager hook, report the forward pass as unverified. A loaded weight
alone cannot establish which version a request used.

**Report the first mismatch** between adjacent stages for each layer and
rank. The old value at a coordinate expected to change indicates a stale
weight. Investigate other differences separately. If readings are missing
or cannot be paired, report the gap and leave the exact point of divergence
unresolved. Limit conclusions to the checked weights and request. After a
fix, repeat the check with a fresh request.
