# Welcome to VeRL-Omni's documentation!

Last updated: 12/31/2026

[VeRL-Omni](https://github.com/verl-project/verl-omni) is a general RL training framework focused on multimodal generative models, built on top of [verl](https://github.com/verl-project/verl). It originated from the multi-modal generation RL effort in `verl`, and now has a dedicated home so it can evolve in a more focused way.

## Scope

VeRL-Omni targets RL post-training for three families of generative models:

1. **Diffusion generative models** for image, video, and audio — e.g., Qwen-Image, Wan2.2.
2. **Unified multimodal understanding + generation models** — e.g., BAGEL, HunyuanImage-3.0.
3. **Omni-modality models** that jointly handle text, image, audio, and video — e.g., Qwen3-Omni.

## Key capabilities

- **Specialized rollout** via [vLLM-Omni](https://github.com/vllm-project/vllm-omni) for high-throughput diffusion and multimodal generation.
- **Flexible reward pipelines** spanning rule-based rewards, model-based rewards, and multimodal reward computation.
- **Modular training backends** that plug into existing parallelism (FSDP, USP) and other optimizations rather than rebuilding the stack from scratch.
- **End-to-end examples and benchmarks** validating co-located sync and separate-async RL on the model families above.
- **High training throughput** — on our reference Qwen-Image FlowGRPO setup, VeRL-Omni achieves **up to ~25% higher end-to-end throughput** than the diffusers-based [`flow_grpo`](https://github.com/yifan123/flow_grpo) reference implementation, driven by vLLM-Omni rollout, FSDP/USP training, and asynchronous reward computation on a dedicated GPU pool.

See {doc}`start/models` for the full model catalogue and which algorithms run on each model.

```{toctree}
:maxdepth: 2
:caption: Getting Started

start/install.md
start/engine_backends.md
start/install_npu.md
start/install_rocm.md
start/install_xpu.md
start/install_mlu.md
start/models.md
start/flowgrpo_quickstart.md
start/diffusion_v1.md
start/omni_v1.md
start/multi_node_training.md
start/model_merger.md
start/metrics.md
```

```{toctree}
:maxdepth: 1
:caption: Configuration

examples/config.md
```

```{toctree}
:maxdepth: 1
:caption: Advanced Features

advanced/diffusion_media_artifacts.md
advanced/multi_turn_image_agents.md
algo/async_reward.md
algo/named_reward_models.md
advanced/fsdp2_reward_models.md
algo/rollout_correction.md
algo/separate_async_omni.md
start/rollout_batching.md
start/http_scorer.md
start/rl_insight.md
```

```{toctree}
:maxdepth: 1
:caption: Algorithms

algo/flowgrpo.md
algo/flowdppo.md
algo/dancegrpo.md
algo/dualgrpo.md
algo/awm.md
algo/gspo.md
algo/dapo.md
algo/diffusion_dpo.md
algo/diffusionnft.md
algo/dgpo.md
algo/diffusionart.md
algo/crd.md
algo/grpo_guard.md
algo/mixgrpo.md
algo/diffusion_opd.md
algo/danceopd.md
algo/omni_opd.md
algo/deterministic_post_training.md
algo/true_on_policy.md
algo/rl_kernel_zero_mismatch.md
algo/duplex_grpo.md
algo/performance.md
```

<!-- Examples grouped by task: overview router, image-generation algorithm
     pages, per-model image pages, video/audio, unified multimodal,
     omni-modality. The check_example_docs_symlinks sanity test requires every
     symlinked example page to stay inside this single toctree. -->
```{toctree}
:maxdepth: 2
:caption: Examples

examples/overview.md
examples/flowgrpo_trainer.md
examples/flowdppo_trainer.md
examples/dpo_trainer.md
examples/minicpm/dpo_trainer_minicpm.md
examples/dancegrpo_trainer.md
examples/flux1/dancegrpo_trainer_flux1.md
examples/grpoguard_trainer.md
examples/mixgrpo_trainer.md
examples/diffusionnft_trainer.md
examples/omninft_trainer.md
examples/dgpo_trainer.md
examples/crd_trainer.md
examples/awm_trainer.md
examples/dualgrpo_trainer.md
examples/diffusionart_trainer.md
examples/prompt_enhancer/grpo_trainer_prompt_enhancer.md
examples/diffusionopd_trainer.md
examples/danceopd_trainer.md
examples/agenticllmgrpo_trainer.md
examples/tdm_trainer.md
examples/pdmd_trainer.md
examples/flowgrpo_trainer_sd35_drm.md
examples/qwen_image/flowgrpo_trainer_qwen_image.md
examples/qwen_image_edit/flowgrpo_trainer_qwen_image_edit.md
examples/qwen_image_21/flowgrpo_trainer_qwen_image_21.md
examples/qwen_image_21/diffusionnft_trainer_qwen_image_21.md
examples/ltx2/flowgrpo_trainer_ltx2.md
examples/ltx2/omninft_trainer_ltx2.md
examples/ltx2/diffusionopd_trainer_ltx2.md
examples/minimax_h3/flowgrpo_trainer_minimax_h3.md
examples/minimax_h3_image/flowgrpo_trainer_minimax_h3_image.md
examples/minimax_h3/diffusionnft_trainer_minimax_h3.md
examples/minimax_h3_image/diffusionnft_trainer_minimax_h3_image.md
examples/boogu_image/flowgrpo_trainer_boogu_image.md
examples/boogu_image/diffusionnft_trainer_boogu_image.md
examples/cosmos3/flowgrpo_trainer_cosmos3.md
examples/bagel/flowgrpo_trainer_bagel.md
examples/gspo_trainer.md
examples/fish_realtime1/grpo_trainer_fish_realtime1.md
examples/qwen3_omni/gspo_trainer_qwen3_omni.md
examples/dapo_trainer.md
examples/stage_skip.md
examples/qwen3_tts/grpo_trainer_qwen3_tts.md
examples/minicpm_o/opd_trainer_minicpm_o.md
examples/minicpm_o/grpo_trainer_minicpm_o.md
```

```{toctree}
:maxdepth: 1
:caption: Performance Tuning Guide

perf/tuning_guide.md
perf/offline_microbatch_tuner.md
perf/diffusion_mfu.md
perf/profiler.md
perf/diffusion_consistency.md
```

```{toctree}
:maxdepth: 1
:caption: Hardware Support

start/flowgrpo_quickstart_npu.md
```

```{toctree}
:maxdepth: 2
:caption: API Reference

api/trainer.rst
api/workers.rst
api/rollout.rst
api/reward.rst
api/pipelines.rst
api/utils.rst
```

```{toctree}
:maxdepth: 1
:caption: Developer Guide

contributing/editing-agent-instructions.md
contributing/ci_cd.md
contributing/pr_lint_checks.md
contributing/testing_guide.md
contributing/testing_a_new_model.md
contributing/integrating_prompt_embedding_cache.md
contributing/integrating_an_omni_model.md
contributing/integrating_a_duplex_model.md
contributing/integrating_a_diffusion_model.md
contributing/integrating_an_i2i_diffusion_model.md
contributing/integrating_a_non_diffusers_model.md
contributing/integrating_a_stepwise_continuous_batching_model.md
contributing/integrating_a_new_policy_gradient_algorithm_for_diffusion_model.md
contributing/integrating_a_new_direct_preference_algorithm_for_diffusion_model.md
contributing/integrating_a_reward_scorer.md
contributing/gpu_smoke_tests.md
contributing/npu_smoke_tests.md
contributing/common_pitfalls.md
```

```{toctree}
:maxdepth: 1
:caption: Community

community/governance.md
community/ai-collaboration.md
```

## Contribution

VeRL-Omni is free software; you can redistribute it and/or modify it under the terms
of the Apache License 2.0. We welcome contributions.
Join us on [GitHub](https://github.com/verl-project/verl-omni) for discussions.

See the [project roadmap](https://github.com/verl-project/verl-omni/issues/700) for planned work.

### Code Linting and Formatting

Lint setup and the commands to run it are in [CONTRIBUTING.md](https://github.com/verl-project/verl-omni/blob/main/CONTRIBUTING.md#code-linting-and-formatting).

### Adding CI tests

If possible, please add CI test(s) for your new feature. See {doc}`contributing/testing_guide` for the L1-L4 test taxonomy, placement rules, and coverage policy. Add the test as described in [CONTRIBUTING.md](https://github.com/verl-project/verl-omni/blob/main/CONTRIBUTING.md#adding-ci-tests). Do not edit workflow YAML.

| Workflow / job | When to use |
|---|---|
| `cpu_unit_tests.yml` | New tests that run without a GPU (file name must end with `_on_cpu.py`) |
| `gpu_smoke.yml` | GPU-requiring tests for trainer, worker, rollout, or agent-loop changes |
| `sanity.yml` | Static / import-level checks under `tests/special_sanity/`, and a lint of the workflow files |
| `l3_nightly.yml` | Tiny-random numerical / perf nightly (see {doc}`contributing/ci_cd`) |
| `l4_convergence.yml` | Real-weight recipe precision job (`workflow_dispatch` on 8-GPU; PR label `L4-npu-ci` on 8-NPU) |

For GPU smoke tests, see {doc}`contributing/gpu_smoke_tests` for how to register
tests in the right group and run them locally.

#### Triggering CI on pull requests

Pull requests run their test workflows only after a maintainer applies a label; see {doc}`contributing/ci_cd`.

Most PR workflows are label-driven. Add a label whose name contains `ci` to run
the matching checks:

| Label | Effect |
|---|---|
| `ci-core` | Core GPU smoke (2 GPUs) (training, reward, rollout modules), gated by `pr_lint` and matching `cpu_unit_tests` in `pr-ci.yml` |
| `ci-e2e-omni` | Omni trainer e2e GPU smoke (2 GPUs), gated by `pr_lint` and matching `cpu_unit_tests` in `pr-ci.yml` |
| `ci-e2e-diffusion` | Diffusion trainer e2e GPU smoke (4 GPUs), gated by `pr_lint` and matching `cpu_unit_tests` in `pr-ci.yml` |
| `ready-for-ci` | The whole CI for the PR: `pr-ci.yml` runs `pr_lint` and matching `cpu_unit_tests` once before the diff-selected GPU smoke groups (up to 8 GPUs) and the full NPU suite, alongside standalone CPU checks (`sanity`, `pre-commit`, `doc`, etc.); a green `ready-for-ci` run means every check the PR's changed paths trigger passed |
| `ci-doc` | Standalone checks (`pre-commit`, `secrets_scan`, plus path-matched `doc`, `example_docs_links`, `sanity`, and `type_coverage_check`) for docs-only PRs without triggering `pr-ci.yml`; satisfies `ci/label-gate` |
| `ci-npu` | Full NPU smoke suite (8 NPUs): core and e2e, gated by `pr_lint` and matching `cpu_unit_tests` in `pr-ci.yml` |
| `ci-npu-core` | Core NPU smoke tests: rollout, engines, agent loop and reward loop, gated by `pr_lint` and matching `cpu_unit_tests` in `pr-ci.yml` |
| `ci-npu-e2e` | NPU end-to-end trainer smokes: FlowGRPO, DanceGRPO, online DPO, DiffusionNFT, GSPO and Qwen3-TTS, gated by `pr_lint` and matching `cpu_unit_tests` in `pr-ci.yml` |
| `L3-nightly-ci` | Runs the L3 nightly cases on the pull request, only when it changes `verl_omni/**`, `tests/nightly/**`, `pyproject.toml`, the workflow file or the L3 pins (the `paths` filter in `l3_nightly.yml`), alongside standalone checks (does not trigger `pr-ci.yml` lint or CPU unit tests and leaves `ci/label-gate` pending; apply `ready-for-ci` for those); removed on the next push like every label containing `ci` |
| `L4-npu-ci` | Runs L4 convergence on the current PR head (8 NPU runner, all registered cases), subject to the workflow paths filter. Release-readiness signal only (leaves `ci/label-gate` pending); removed on the next push and cancelled when revoked. |

Until a maintainer applies a PR-CI label or `ci-doc`, `drop-ci-labels.yml` keeps the `ci/label-gate` commit status `pending` so unlabeled pull requests do not appear all-green. Labels containing `ci` are removed automatically when new commits are pushed, returning `ci/label-gate` to `pending`; re-apply the label after each update.
