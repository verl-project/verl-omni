# TransferQueue field projection benchmark

Last updated: 12/28/2026

Benchmarks TransferQueue field projection and driver-local post-step metrics
for the V1 diffusion trainer: it writes a synthetic payload (SD3.5-shaped by
default) into a local TransferQueue storage, then measures driver-returned
tensor bytes and read latency for the projected training/rollout fields.

```bash
python tools/tq_field_projection_benchmark/benchmark_diffusion_tq_field_projection.py \
    --read-mode training --batch-size 2 --steps 2 --storage-units 1 --warmup 1 --iterations 5
```

Run it from the repository root so the `verl_omni` imports resolve; it needs
`ray`, `transfer_queue` and `torch` installed. Read modes, batch shapes and
storage units parameterize the synthetic payload; nothing here starts a
trainer or touches a live run. Use it to size driver-side trajectory reads
when step time is dominated by data transfer between worker groups.
Documented in [Tuning and Improving MFU](../../docs/perf/tuning_guide.md).
