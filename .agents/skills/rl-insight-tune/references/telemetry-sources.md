# Locate RL-Insight Signals in Local Files

Use the [verl-omni Trainer V1 dashboard JSON](https://github.com/verl-project/rl-insight/blob/main/rl_insight/config/services/grafana/dashboards/verl-omni/verl_omni_trainer_v1_with_vllm_omni_engine.json) to identify the row and its data source. If the run used a different revision, check the dashboard shipped with that deployment. In the current JSON, `spec.layout.spec.rows` names the rows and `spec.elements` contains panel queries. Use the query groups, span predicates, and metric selectors to locate data on disk.

| Dashboard row | Data source | What to extract |
| --- | --- | --- |
| `rl state timeline` | Tempo | Spans with `monitor.trace_segment=state_interval` and a nonempty `state_lane_id`. Keep lane, span name, start, duration, and trace/span IDs. |
| `training metric` | Tempo | From service `rl_insight_monitor`, select spans with `monitor.trace_segment=metric_log` and populated `global_step` and `metric.value`. Discover available names from `metric.name`, then keep step, name, value, and timestamp. Some older runs also saved trainer scalars as `rl_insight_monitor_*` series in Prometheus. |
| `vllm-omni engine metric` | Prometheus | Use `vllm_omni:.*` for pipeline/diffusion series and `vllm:.*` for the wrapped AR engine. Keep `model_name`, `stage`, `replica`, and instance labels when present. |
| `transfer queue metric` | Prometheus | Use `tq_.*`. Keep `partition_id`, `task_name`, `op_type`, and storage-unit labels so queue and operation series stay distinct. |
| `hardware metric` | Prometheus | Use the dashboard's `rl_insight_monitor_rlinsight_.*` families for host, Ray process, Ascend NPU, and NVIDIA GPU series. Keep `node` and `device_index` where present. Older exports may contain raw exporter names. |

Filter by the same UTC window and, where present, `project` and `experiment_name`. If a tag is absent, verify ownership using the run window and a known endpoint, rank, node, or device. Record ambiguous overlaps and gaps.

## Read Prometheus snapshots

Locate the TSDB using `--storage.tsdb.path` or the deployment configuration. RL-Insight managed deployments default to `~/.rl-insight/data/prometheus`. Use a consistent filesystem snapshot or a copy taken while Prometheus is stopped. For historical windows fully covered by persisted blocks, a copy of those complete blocks is enough. A window that includes unflushed samples also needs the relevant head data.

Use the matching [promtool](https://prometheus.io/docs/prometheus/2.55/command-line/promtool/). Set `SERIES_SELECTOR` to the row's metric family and run labels, for example `{__name__=~"vllm_omni:.*|vllm:.*",experiment_name="my-run"}`. Time bounds are Unix milliseconds.

```bash
mkdir -p evidence
promtool tsdb dump --sandbox-dir-root=evidence \
  --match="$SERIES_SELECTOR" --min-time="$START_MS" --max-time="$END_MS" \
  "$TSDB_SNAPSHOT" > evidence/samples.txt
```

Keep timestamps and labels when parsing the dump. Use reset-aware increments for counters and classic histogram buckets. Legacy trainer gauges can repeat the same step across scrapes. Use a step-aligned export or trainer log when the series alone does not identify the step.

## Read Tempo blocks

Find the backend in `storage.trace`. For local storage, find the blocks under `storage.trace.local.path`. Read a consistent local copy of persisted blocks and metadata with the original tenant and block layout. Use the matching [Tempo CLI](https://grafana.com/docs/tempo/latest/operations/tempo_cli/) to select blocks overlapping the run window. `TEMPO_BLOCKS` is the copy's root and `TEMPO_TENANT` is the tenant directory, typically `single-tenant` in single-tenant deployments.

```bash
tempo-cli list blocks --backend=local --bucket="$TEMPO_BLOCKS" "$TEMPO_TENANT"
```

Use `tempo-cli query trace-id --backend=local --bucket="$TEMPO_BLOCKS" "$TRACE_ID" "$TEMPO_TENANT"` for a known trace ID. For a complete window, read the selected blocks with a local reader such as PyArrow. Inspect the persisted filenames and `meta.json`; Tempo 2.6.1 vParquet4 stores the payload as `data.parquet` and records its version in `format`. Check `view schema` and block metadata for the layout and dedicated attribute columns. [vParquet4](https://github.com/grafana/tempo/blob/v2.6.1/tempodb/encoding/vparquet4/schema.go) stores spans under `rs` → `ss` → `Spans`. Apply the row predicates above, filter by actual span timestamps, and deduplicate by trace and span ID. For step plots, align the extracted scalar values by `global_step`.

## When original blocks are unavailable

Check the run's archived exports. Range-query JSON files may preserve metric labels, timestamps, and values. Trace-search JSON with only trace IDs, root names, start times, and durations provides trace summaries. Reconstructing lanes and per-step scalar spans requires archived span payloads or the original Tempo blocks. Record the available coverage with the evidence.

For deciding what to inspect and tune, use the [metric decision table](tuning-options.md#signals-and-tuning-decisions).
