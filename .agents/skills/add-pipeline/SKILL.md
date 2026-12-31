---
name: add-pipeline
description: Router for adding a diffusion or omni pipeline to verl-omni. Classifies the task (new architecture vs new algorithm; policy-gradient vs direct-preference) and points at the authoritative guide under docs/contributing/. Use when integrating a new model, or a new model+algorithm pair such as flow-GRPO / DPO / NFT / DanceGRPO.
---

# Add a Pipeline

`docs/contributing/` owns the steps and the final checklist for every case below.
This skill routes you to the right guide and adds only what those guides leave
out. Open the guide — do not work from a remembered procedure.

## Step 0 — Classify, on two axes

Architecture and algorithm integration are orthogonal: one algorithm reaches any
number of architectures through the adapter pair, and vice versa.

**Adding an algorithm?**

| Trains from | Family | Guide |
| ----------- | ------ | ----- |
| reverse-trajectory logprob ratios + advantages (FlowGRPO, MixGRPO, DanceGRPO) | policy gradient | `integrating_a_new_policy_gradient_algorithm_for_diffusion_model.md` |
| final samples, rewards, or chosen/rejected pairs (offline DPO, DiffusionNFT) | direct preference | `integrating_a_new_direct_preference_algorithm_for_diffusion_model.md` |

Read `## Classify the Algorithm First` at the top of the direct-preference guide
even if you land on the policy-gradient one: it also splits offline vs online and
maps each family to its trainer (`PolicyGradientRayTrainer` /
`DirectPreferenceRayTrainer`) and FSDP engine. A new algorithm's differences live
in the training adapter's `DiffusionModelBase` hooks the engine dispatches, not
in a new engine: `NFTDiffusersFSDPEngine` dispatches all four
`DiffusionModelBase` hooks, while `DPODiffusersFSDPEngine` (offline and online
diffusion DPO) dispatches only `prepare_model_inputs` and builds its pair
inputs and outputs in the engine
([trainer](../../rules/trainer.md) says when a new engine class is warranted).
That decides
`algorithm.trainer_type` and `algorithm.sample_source`, which nothing else in the
repo infers for you.

**Adding an architecture?**

| Model | Guide |
| ----- | ----- |
| diffusers text-to-image | `integrating_a_diffusion_model.md` — read first, the rest extend it |
| diffusers image-edit / I2I | `integrating_an_i2i_diffusion_model.md` |
| a `nn.Module` that diffusers cannot load | `integrating_a_non_diffusers_model.md` |
| multimodal autoregressive (omni) | `integrating_an_omni_model.md` |
| step execution on an adapter that already works | `integrating_a_stepwise_continuous_batching_model.md` |

Both at once? Architecture first — an algorithm can only be paired with an adapter
that already exists.

**Also training the text encoder in diffusion model?** That is composite training. Keep the DiT in
`diffusers_training_adapter.py` and put a `DiffusionModelARBase` subclass in
`ar_training_adapter.py`. Follow "Composite AR training adapter" in
`docs/contributing/integrating_a_diffusion_model.md`. Do not fold that setup into
the DiT adapter, and do not register an AR adapter when the text encoder is frozen.

**Rollout behavior runs through an agent loop** (`verl_omni/agent_loop/`), selected
per sample by `agent_name` with `actor_rollout_ref.rollout.agent.default_agent_loop`
as the fallback. Reach for a stock loop plus adapter hooks — "Select the rollout
loop" in `integrating_an_omni_model.md` §6 and the composite note in
`integrating_a_diffusion_model.md` cover selection; registering a new loop is a
last resort.

## Step 1 — Find the closest pair to copy

List the live registry rather than guessing at a template:

```bash
grep -rhoE '@[A-Za-z]+\.register\([^)]*\)' verl_omni/pipelines/*/*adapter*.py | sort -u
```

`DiffusionModelBase` / `DiffusionModelARBase` / `OmniModelBase` rows are training
adapters, `VllmOmniPipelineBase` / `OmniRolloutPipelineBase` rows are rollout
adapters; a pair with no rollout row reuses another package's pipeline.
Copy the closest package, then share rather than fork
([code-style](../../rules/code-style.md#reuse-over-duplication)).

## Step 2 — Work the guide's checklist literally

Every guide ends in a `- [ ]` checklist — work it item by item; between them the
checklists cover what is most often missed: the star-import in `verl_omni/pipelines/__init__.py`
(without it the adapter is invisible and nothing errors at import time), mirroring a
new pipeline config field in **both** `diffusion_rollout.yaml` and
`diffusion_model.yaml`, and, when a reviewer asks for it, wiring a smoke test into `tests/gpu_smoke/`. Which tests the integration owes on each device, and when a smoke is warranted: [testing_a_new_model.md](../../../docs/contributing/testing_a_new_model.md).

## Step 3 — When the run is wrong rather than broken

`docs/contributing/common_pitfalls.md` is symptom-first: fp32 latent/scheduler
precision loss, RoPE sequence-length mismatch, per-request vs per-GPU SDE seeding.
Check it before debugging a reward curve that trains but diverges from diffusers.

## Step 4 — Test, then open the PR

Adapter-boundary CPU tests: [run-cpu-tests](../run-cpu-tests/SKILL.md); which tests the integration owes on each device: [testing_a_new_model.md](../../../docs/contributing/testing_a_new_model.md).
Title, trailers, duplicate-work checks: [commit-and-pr](../commit-and-pr/SKILL.md).

<!--
MAINTAINER GUIDE — this file must stay a router. If you catch yourself restating a
guide's steps here, edit the guide instead. Update the tables when a guide is
added, renamed, or changes scope. Also add or update the matching link in
CONTRIBUTING.md (and the Developer Guide toctree).
-->
