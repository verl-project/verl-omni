# Independent Nsight profiling integrations

Last updated: 11/30/2026.

Rollout, reward, and dedicated GPU metrics integrations live in `verl_omni.utils.profiling`. Common worker profiling primitives remain in `verl.utils.profiler`. See [the profiling recipes](profiler.md) for usage and experiment collection.

## Launch options

`resolve_ray_actor_profiler_config` copies a role's config and resolves its capture window. `build_ray_actor_nsight_launch_options` selects the role's rank and renders the options before Ray creates the process. An explicit `capture-range-end` is preserved. The manager and trainer must drive the corresponding start/stop boundaries.

The `o` option is an output-name template. For independent actors, `{role}` and `{rank}` are replaced at launch, while `%q{RANK}` is replaced with the actor's profiling rank. Nsight resolves `%h` and `%p` to the hostname and process ID. An output name with no `{role}` or `{rank}` receives a `<role>.rank<rank>.` prefix; an omitted output name defaults to `<role>.rank<rank>.%h.pid%p`. Automatically generated fields use dots as separators; explicit templates keep their existing separators. Include `%p` when using automatic report relocation so each process can identify its own reports.

## GPU metrics

`create_gpu_metrics_profiler` creates a dedicated actor on the controller's node when Nsight profiling, selected steps, and nonempty `gpu_metrics_nsight_options` are configured. The options require `capture-range: cudaProfilerApi`. The returned manager provides synchronous `start_profile` and `stop_profile` methods; disabled collection returns `None`. The diffusion V1 trainer owns this lifecycle.

## Finish command

vLLM rollout servers attempt report relocation when enabled, but do not execute their own `finish_hook_cmd`, even after the last profiled step. Arrange collection through a training worker's finish command or a separate collection step; do not rely on the rollout server's command to upload its reports.
