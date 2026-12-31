# Testing a New Model Integration

Last updated: 12/30/2026.

This guide says which tests a model integration owes on each device — CPU, GPU and NPU — and when an accelerator smoke is warranted. Placement, naming, the CI-test tier, the per-test runtime budget and the subprocess rules live in [testing_guide.md](testing_guide.md); this guide only decides what to add. It applies to a new loss on an existing architecture, a new architecture or pipeline package, a new trainer or engine capability, and a device port of an existing model.

## Table of Contents

- [Decide What the Change Is](#decide-what-the-change-is)
- [Accelerator Smokes Are Added on Request](#accelerator-smokes-are-added-on-request)
- [CPU Tests Every Integration Owes](#cpu-tests-every-integration-owes)
- [Parity: The Stateless Train-Rollout Check](#parity-the-stateless-train-rollout-check)
- [Trainer e2e: Only for a New Infra Cell](#trainer-e2e-only-for-a-new-infra-cell)
- [NPU](#npu)
- [Checklist](#checklist)
- [What Reviewers Ask For](#what-reviewers-ask-for)

## Decide What the Change Is

Pick the row that matches the pull request; the columns are the sections below. A pull request that covers several changes — an architecture and a loss, say — combines the requirements of every matching row. The GPU columns describe a pull request that targets GPU; one that targets NPU still owes the CPU columns and the NPU requirements under [NPU](#npu), and none of the GPU columns.

| The change | CPU unit tests | Parity (CPU) | Parity (GPU) | Accelerator smoke | Trainer e2e |
| --- | --- | --- | --- | --- | --- |
| A new loss on an existing architecture | loss test | — | one entry per `(architecture, algorithm)` key (owed; no lane runs it yet) | on request | none |
| A new architecture (pipeline package) | adapter tests, builder, merger row | processor parity | one entry per architecture class (owed; no lane runs it yet) | on request | none |
| A new infra cell: trainer mode, actor backend or engine class, SP>1, rollout TP>1, full-parameter training, teacher pool, managed reward model | its own unit tests | — | — | the lane runs it | one, on the cheapest model |
| A device port of an existing model (an NPU launcher, an Ascend kernel) | launcher test | — | — | only when the pull request targets that device | none; `*_npu.py` core test for an NPU-only module ([NPU](#npu)) |

A *loss* is FlowGRPO, DiffusionNFT, online DPO, DiffusionART, DanceGRPO, GSPO, GRPO or a new registry entry of that kind. An *architecture* is a class registered with `DiffusionModelBase` / `VllmOmniPipelineBase`, with `OmniModelBase` / `OmniRolloutPipelineBase`, or a `DiffusionModelBase` adapter wrapping a `NonDiffusersModelBase` module for a model trained outside diffusers. An *infra cell* is defined under [Trainer e2e](#trainer-e2e-only-for-a-new-infra-cell).

## Accelerator Smokes Are Added on Request

Every registered smoke script spends accelerator time on every run of its lane, so a smoke is added when a reviewer asks for it, on the device the pull request targets. A pull request that runs a pipeline on GPU may add a GPU smoke; it owes no NPU test. A pull request that targets NPU may add an NPU smoke; it owes no GPU test. There is no symmetry between devices, and an integration is complete without an accelerator smoke when nobody asked for one.

The existing integration guides describe the mechanics: [Step 6 of the diffusion guide](integrating_a_diffusion_model.md#step-6--smoke-test-on-request) and [the omni integration checklist](integrating_an_omni_model.md#10-integration-checklist). A smoke script lives under `tests/special_e2e/`, runs the full pipeline against a `tiny-random/<ModelName>` checkpoint, and passes when it exits `0` and meets its own contract — nonzero reward scores where the task yields them, or finite gradients where random data can give zero rewards (the omni guide's backend check for its arithmetic task). It is wired into one lane: in `tests/gpu_smoke/` with a matching selector pattern and selector assertion, or in `tests/npu_smoke/`, where the group is chosen by pull-request label. In online CI a smoke either runs or fails; it never skips ([testing_guide.md](testing_guide.md#scope)).

## CPU Tests Every Integration Owes

These run in the CPU unit job on every matching pull request and are owed without being asked, together with the CPU-tier parity cases below. They follow the [quality and runtime budget](testing_guide.md#test-quality-and-runtime-budget).

- **Adapter boundary tests** under `tests/pipelines/test_<model>_*_on_cpu.py`: the training and rollout adapters resolve from the registries as a pair, the I/O-spec artifacts are declared, `prepare_model_inputs` and the training forward run on tiny inputs, and the rollout adapter builds its request from a batch. `test_pipeline_registry_contracts_on_cpu.py` discovers every registered diffusion package and fails unless each online `DiffusionModelBase` key has a `VllmOmniPipelineBase` twin; the only exemption is `_OFFLINE_ONLY_DIFFUSION_KEYS`.
- **A loss test**, for a new loss: the registry resolves it and the math holds on tiny tensors (advantage, mask and KL terms at the shapes the trainer uses). `test_diffusion_core_algos_on_cpu.py` is the pattern.
- **A launcher test**, when the integration ships an `examples/**` recipe. Every omni launcher is covered by `tests/utils/test_omni_trainer_launchers_on_cpu.py`, a removed-key pin over every `*.sh` that launches `main_omni`; a new recipe joins it with no entry of its own. For the recipe's own wiring, copy the stub-trainer shape of `tests/utils/test_qwen3_omni_veomni_npu_launcher_on_cpu.py`: a `bash` run against a stub `python3` that captures `argv`, then the overrides composed in-process with Hydra `compose`. No strict-Hydra sweep covers every entrypoint yet.
- **A tiny-random builder**, when the model needs checkpoints for parity or a smoke: `tests/special_e2e/build_<model>_tiny_random.py`, with `skip_if_exists` and a `tiny_checkpoint.json` marker so a cached checkpoint is reused and a stale one rebuilt (`build_minimax_h3_tiny_random.py` is the reference).
- **A merger registry row**, when the checkpoint can be merged: `verl_omni/model_merger/architectures.py` plus the matching case in `tests/model_merger/test_architectures_on_cpu.py`.
- **No skip guards.** A dependency the test needs is declared and installed. `pytest.importorskip` becomes the import. A precondition `skipif` becomes an assertion. A hardware guard becomes an autouse fixture, so the module stays importable on any device and the guard fails at setup instead of skipping.

## Parity: The Stateless Train-Rollout Check

Parity is the check that the training path and the rollout path agree on the same tiny weights and inputs, without a trainer, Ray or a server: same tokens or latents in, both paths forward, outputs compared, finiteness asserted. It is what catches a dependency bump that silently moved an upstream contract, which is why it is owed for every architecture and every loss that runs on the device the pull request targets, rather than on request; an NPU-only architecture owes the same check on NPU, pending a lane. Today only the CPU tier runs in CI: the GPU tier is owed as soon as a lane can run it, and until then its cases are manual.

- **CPU tier — upstream contracts.** The facts a pin bump can break, each pinned at the upstream symbol: the processor expands and collapses placeholders identically on both sides (`test_qwen3_omni_video_processor_on_cpu.py`, `test_minicpm_prompt_parity_on_cpu.py`); the verl methods the trainers override keep their call shape, and the verl dataloader resolvers accept the modes verl-omni emits (`test_verl_override_signatures_on_cpu.py`, `test_omni_streaming_dataloader_on_cpu.py`). A new adapter adds its processor to these cases.
- **GPU tier — per architecture class and per key.** The diffusers module and the in-process vLLM-Omni module are built from one in-memory state dict and compared on noise prediction and on the shared scheduler's log-prob; the training adapter's loss and gradient must be finite. A non-diffusers architecture compares its native training module with its rollout module the same way. One entry per architecture class and one per online `(architecture, algorithm)` key. No parametrized harness over the registries and no smoke lane runs a GPU parity case yet. A new architecture therefore adds the CPU-tier parity now and writes the GPU case as a manual test that builds on `tests/pipelines/test_qwen_image_21_consistency.py` for the in-process vLLM-Omni build (it needs `QWEN21_MODEL_PATH` and is wired into no lane) but not on its assertions: that file records prediction errors under `torch.no_grad()` and asserts no tolerance, so the new case must assert the prediction tolerance, the shared-scheduler log-probability, and finite loss and gradient from the training adapter. The diffusers-backend comparison in `test_diffusers_generic_rollout_on_cpu.py` (13 cases with negative controls, `TOL = 1e-5`) already runs in the CPU job.
- **What parity does not cover** is what a trainer e2e is for: Ray placement, weight-sync topology, the agent loop, the streaming dataloader, checkpoint and recovery, teacher and reward pools, and numerics at production shapes.

## Trainer e2e: Only for a New Infra Cell

A trainer e2e is the only way to exercise an infra cell, and the suite keeps exactly one per cell on the cheapest model. The axes are trainer mode (v1 sync, separate-async, colocate-async; omni sync, separate-async, colocate-async; offline), actor backend and engine class (diffusers-FSDP with the PPO, DPO or NFT engine, VeOmni, FSDP2, FSDP1), sequence parallel above 1, rollout tensor parallel above 1, full-parameter training, teacher pool, managed reward model, and remote-code checkpoints with frozen towers. A new loss or a new architecture never opens a cell, so neither adds a trainer e2e.

When a change does open one, the entry is a `tests/special_e2e/run_<algo>_<model>.sh` script, a `run_test` line in the matching `tests/gpu_smoke/run_gpu_smoke_<group>.sh`, and selector patterns in `tests/gpu_smoke/select_gpu_smoke_groups.py` with their assertions in `test_gpu_smoke_selector_on_cpu.py` — for the smoke script and for the production paths it exercises (a new adapter under `verl_omni/pipelines/`, not only the script), so that a later change to the adapter selects the lane that runs it. An `_on_cpu.py` file selects no lane: the selector drops every changed file outside `gpu_smoke.yml`'s `paths:` filter, which negates `tests/**/*_on_cpu.py`, so a CPU launcher test alone routes a change to no smoke group. `test_gpu_smoke_selector_on_cpu.py` is a protected check: its assertions ride a checks-only pull request, or a new `tests/special_sanity/test_*.py` file (which the policy exempts) carries them. A change that targets NPU wires its entry into `tests/npu_smoke/run_npu_smoke_e2e.sh` instead; that lane is chosen by label, so there is no selector pattern to add. No registry enforces the one-per-cell rule yet; the selector test pins each entry's lane.

## NPU

A pull request targets NPU when it ports a recipe to Ascend or adds a module that exists on NPU alone; such a pull request owes, without being asked, a CPU launcher test for its `examples/**npu*.sh` launcher and, for an NPU-only kernel or module, an `*_npu.py` test in the NPU core group (`run_npu_smoke_core.sh`). The NPU e2e smoke — a `tests/special_e2e/run_<algo>_<model>_npu.sh` wrapper that sources `lib_npu_e2e.sh` and an entry in `tests/npu_smoke/run_npu_smoke_e2e.sh` — is an accelerator smoke and follows the on-request rule. A GPU integration adds none of this, and an NPU port adds no GPU test.

## Checklist

| Item | CPU | GPU | NPU |
| --- | --- | --- | --- |
| Adapter boundary tests under `tests/pipelines/` | owed | — | — |
| Loss test (new loss) | owed | — | — |
| Launcher test (new `examples/**` recipe) | owed | — | owed for an NPU launcher |
| `*_npu.py` core test (NPU-only kernel or module) | — | — | owed |
| Tiny-random builder with `skip_if_exists` (when checkpoints are needed) | owed | used by parity and smoke | used by smoke |
| Merger registry row (mergeable checkpoints) | owed | — | — |
| Parity: processor and upstream contracts | owed | — | — |
| Parity: per architecture class and per key | — | owed; no lane runs it yet | owed on NPU; no lane runs it yet |
| Trainer e2e | — | one per new infra cell | one per NPU-targeting infra cell, wired into `run_npu_smoke_e2e.sh` |
| Accelerator smoke (by request, target device only) | — | on request | on request, NPU-targeting pull requests only |
| No skip guards anywhere | owed | owed | owed |

## What Reviewers Ask For

Reviewers ask for a validation reward curve on model integrations more often than for any test; put it in the pull request description with the recipe and the step count. The tests above are what the suite needs from you; the curve is what the reviewer needs from you.
