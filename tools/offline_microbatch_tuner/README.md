# Offline microbatch tuner

Last updated: 12/28/2026

`tune_microbatch.py` compares a finite list of microbatch sizes for one
offline, trusted, single-process worker. The controller plans trials, isolates
each run in a private work directory and aggregates verdicts; it never builds
batches, launches Ray or touches an active trainer. The worker owns model
setup, warmup and restore, the measured updates and the numerical witnesses.

| Entry | Purpose |
| --- | --- |
| `tune_microbatch.py` | Offline search controller: plan/workload schemas, subprocess isolation, aggregate verdicts. |
| `sd35_microbatch_worker.py` | SD3.5 actor-update worker using the real `PPODiffusersFSDPEngine` and `diffusion_loss`. |
| `ar_token_budget_worker.py` | AR token-budget replay worker measuring admission and pack witnesses. |

```bash
python tools/offline_microbatch_tuner/tune_microbatch.py \
    --plan plan.json --workload workload.json --output /tmp/search -- \
    python tools/offline_microbatch_tuner/ar_token_budget_worker.py --mode run ...
```

The controller and worker exchange signed JSON manifests; the same frozen
workload, initial state and random state must back every candidate. This is
not a dynamic memory-budget search and does not measure rollout, throughput
or convergence. Documented in
[Offline microbatch tuning](../../docs/perf/offline_microbatch_tuner.md).
