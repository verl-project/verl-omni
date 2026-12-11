# Trace V1 media traffic through TransferQueue

Last updated: 12/11/2026.

Use this opt-in trace to identify which V1 producers and consumers move media or trajectories.
It covers the diffusion batch writer, driver and deferred actor/reference reads, and the pinned
verl understanding worker's metadata-based materialization. Each observed operation produces one
JSON line. The capture reads sizes from the actual client tensors and serializer frames.

## Capture a short run

Use a fresh trace directory for each job. Run the Wan recipe twice with the same data,
checkpoint, seeds, reward configuration and parallel topology:

```bash
wan=examples/dancegrpo_trainer/wan22/run_wan22_5b_t2v_hpsv3_v1.sh
trace_dir=+ray_kwargs.ray_init.runtime_env.env_vars.VERL_OMNI_TQ_TRACE_DIR
bash "$wan" "$trace_dir=$PWD/traces/wan-full" trainer.v1.worker_side_trajectory=false
bash "$wan" "$trace_dir=$PWD/traces/wan-projected" trainer.v1.worker_side_trajectory=true
```

For understanding, prepare the AVQA training and validation parquet files as described in
the Qwen3-Omni AVQA launcher. It uses image and audio inputs with the Qwen processor.
Confirm the capture includes processor tensors before interpreting the measurements:

```bash
qwen=examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_avqa_v1.sh
bash "$qwen" "$trace_dir=$PWD/traces/qwen-avqa"
jq -se 'any(.[]; (.fields.multi_modal_inputs.tensor_bytes // 0) > 0)' traces/qwen-avqa/*.jsonl
```

The runtime environment enables tracing in roles when they import `verl_omni` through
the normal recipe. Use shared storage or collect the files from each host. Files are
separated by hostname, PID and a unique suffix. A short capture bounds disk usage.

## Read a trace

The following command reports the sum of client-decoded SimpleStorage data reply frames
for each observed read. A dash means there was no observed data reply.

```bash
jq -r '
  select(.api // "" | contains("get")) |
  ([.messages[] | select(.direction == "decode" and .type == "GET_DATA_RESPONSE") | .frame_bytes]) as $bytes |
  [.ray_task, .api, (.fields // {} | keys | join(",")),
   (if ($bytes|length) > 0 and ($bytes|all(. != null)) then ($bytes|add) else "-" end),
   (.elapsed_ns / 1000000)] | @tsv
' traces/wan-full/*.jsonl
```

The columns are the Ray task, API, returned fields, encoded reply bytes and client elapsed
milliseconds. `caller` gives the trainer or worker call site when available.

- **Logical payload.** `fields` counts tensor, numeric NumPy array and byte-buffer values in
  each column, including supported values nested inside multimodal inputs. Two views of one
  tensor count separately here. Python object overhead and strings are outside this measure.
- **Local backing storage.** `unique_tensor_storage_bytes` counts the complete storage of
  strided tensor values once per device in one operation. A small view can retain a larger
  allocation. Nested tensor values are included. Ragged indexing metadata, allocator capacity,
  server replicas and cluster memory high-water marks require separate measurements.
- **Transport and time.** `messages` reports observed ZMQ message type, direction, peer,
  encoded frame bytes and codec time. Inspect control messages separately from bulk data.
  An encoded frame can precede a failed send. Transport headers, retransmissions and bulk
  transfers on other backends are outside this probe. `elapsed_ns` measures the client call.
  Async calls can overlap. Use trainer step metrics for exposed step time and compare untraced
  runs for throughput.
- **Diffusion assembly.** A `driver.training_read` or `worker.trajectory` record covers the
  full consumer call. Its `id` matches `consumer_id` on the nested queue operation. Subtract
  `queue_ns` and `trace_finalize_ns` from its `elapsed_ns` to inspect local preparation and
  remaining probe overhead. The worker's `input_keys` include padding duplicates, while the
  queue request lists each distinct key once.
- **Identity and lifetime.** Join KV reads and writes using the run, partition and ordered
  row keys. Single-row status writes record running, finished and failed groups, including
  groups that never publish candidate rows. Batched put tags include the generation batch, prompt position, policy steps and retry or
  attempt identity when the producer provides them. For native worker reads, match the
  ordered `storage_partitions` and `storage_indexes` against successful puts within the same
  row lifetime. A successful clear ends logical retention. Physical storage release, kernel
  completion and an attempt identifier absent from the producer cannot be inferred from it.
  `error_type` marks failed or cancelled calls.

## Integration control

```bash
python -m pytest -qs tests/tools/test_tq_trace.py
```

The CPU control starts a private Ray cluster with pinned TransferQueue SimpleStorage. It
compares full and projected reads in reversed row order, then exercises upstream verl's
understanding materializer on a nested processor-input column. It checks actual reply frame
sizes, payload equality and producer/consumer row identity. A representative training run is
still needed to attribute model step time.

## Design references

NeMo-RL separates claiming a sample from fetching explicit columns on a worker.
Reverb distinguishes independently sampled items from the backing elements they share.
Cornserve's Sidecar separates receiving a buffer from signaling completion. Those
distinctions drive the requested-field, allocation and lifetime measurements here.
[NeMo-RL interface](https://github.com/NVIDIA-NeMo/RL/blob/1a85f3ab2da60d4c64e849a26a56efc818086a6e/nemo_rl/data_plane/interfaces.py#L671-L750),
[Reverb tables](https://github.com/google-deepmind/reverb#tables),
[Cornserve Sidecar](https://cornserve.ai/architecture/sidecar/).
