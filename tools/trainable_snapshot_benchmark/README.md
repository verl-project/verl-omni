# Trainable snapshot benchmark

Last updated: 12/28/2026

Measures steady-state snapshot overhead for V1 diffusion training with LoRA:
full-parameter versus trainable-only (adapter-prefix) snapshots on two CUDA
ranks, including unmerged weight synchronization and manual parameter offload.

| Entry | Purpose |
| --- | --- |
| `benchmark_trainable_snapshot.py` | Two-rank torchrun harness; pins source, checkpoint and imported `verl` revisions into a provenance manifest with per-file SHA-256 digests. |
| `snapshot_benchmark_metrics.py` | Paired metric aggregation over full/trainable arms (`arm_order`, `summarize_pairs`). |

```bash
torchrun --standalone --nproc-per-node=2 tools/trainable_snapshot_benchmark/benchmark_trainable_snapshot.py \
    --model /path/to/model --output /tmp/qwen-snapshot --run-id <id> \
    --checkpoint-revision FULL_MODEL_COMMIT --source-revision FULL_CODE_COMMIT \
    --checkpoint-manifest /path/to/transformer-shards.manifest --layers 60 --lora-rank 64
```

Requires Linux/glibc and exactly two CUDA ranks; budgets host memory for two
retained snapshots plus temporary cloning. The provenance check aborts when any
pinned source diverges from its declared revision. Depths select transformer
prefixes and are not full-model quality benchmarks. Documented in
[Diffusion V1 training](../../docs/start/diffusion_v1.md).
