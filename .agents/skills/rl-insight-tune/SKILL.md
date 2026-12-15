---
name: rl-insight-tune
description: Tune verl-omni configuration using RL-Insight metrics, timelines, and hardware telemetry. Use for measured configuration experiments on throughput, training quality, and memory.
---

# Tune Experiments with RL-Insight

Use RL-Insight evidence to identify a bottleneck, test a configuration change, and repeat the comparison. For Python/PyTorch hot-path changes, use [perf-tuning](../perf-tuning/SKILL.md).

## 1. Establish a baseline

- Read the launcher and resolved configuration. Identify trainer and rollout roles and their device allocations.
- Define the objective and acceptable trade-offs. Match the workload, evaluation settings, and run phases across comparisons.

## 2. Read telemetry from files

- Before running an experiment, configure and verify the required exporters using this repository's RL-Insight integration guide, [`docs/start/rl_insight.md`](../../../docs/start/rl_insight.md).
- For analysis, use [the verl-omni dashboard rows and offline readers](references/telemetry-sources.md) to locate each signal. Read only local Prometheus TSDB snapshots, Tempo blocks, or previously archived exports.
- Scope both datasets to the same `experiment_name` and time window. If a tag is missing, verify the source within the known run window. Check coverage for training, evaluation, rollout, queues, and hardware.

## 3. Diagnose from metrics

- Use the [metric decision table](references/tuning-options.md#signals-and-tuning-decisions) to align timeline intervals with training, engine, queue, and hardware signals. Check overlap, critical-path waits, and uneven work across ranks or replicas.
- Identify the stage limiting consumed work and choose a candidate from the [tuning options](references/tuning-options.md). Explain which observed signal the change should improve.

## 4. Test one hypothesis

- Verify that the installed trainer or backend reads the candidate setting. State which metric should move and which throughput, quality, or memory measure will decide the result.
- Test one hypothesis at a time. Record settings that must move together and keep the comparison workload fixed.

## 5. Compare and decide

- Verify that the setting took effect. For small or noisy effects, run at least three matched baselines, report their range, and repeat the baseline alongside the final candidate when conditions may have drifted. Treat effects within the observed spread or with insufficient repeats as inconclusive.
- For async supply changes, report whole-run results including startup and compare a matched window after buffer fill. Verify that a claimed sustained gain persists in the later window.
- Compare throughput, evaluation quality or numerical consistency, and peak memory. If consumed work per step differs beyond baseline variation, report trajectories/s and tokens/s side by side and mark the throughput comparison inconclusive. Check policy staleness and off-policy drop counts when available before retaining an async change.

- Record the config delta, measurement window, baseline and candidate results, decision, and evidence location. Keep, revert, or mark the change inconclusive. Use the result to choose the next hypothesis.
- If deeper operator-level optimization is needed, use the [profile skill](../profile/SKILL.md) to select the profiler for the active backend and capture the affected phase.

<!--
MAINTAINER GUIDE — Recheck this workflow when RL-Insight storage, telemetry, or
the linked tuning guides change.
-->
