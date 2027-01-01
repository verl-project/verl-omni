# Wan replay precision

Compare FP32, BF16, FP16 and scaled FP8 storage on the same Wan trajectory.
The JSON report measures changes in log probabilities, clipping decisions
and output projection gradients against FP32 replay.

Follow the [replay guide](../../docs/perf/wan_replay_precision.md) to prepare
prompt embeddings and run both noise settings on CUDA. To list all options,
run this command from the repository root in your verl-omni environment.

```bash
python tools/wan_replay_precision/benchmark_wan_replay_precision.py --help
```
