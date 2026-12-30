# AWM (Advantage Weighted Matching)

Last updated: 12/18/2026.

AWM ([paper](https://arxiv.org/abs/2509.25050)) is an online forward-process
algorithm: rollouts stay on the deterministic ODE sampler (noise level 0), the
actor re-noises the final clean latents at a few shared forward timesteps, and
the per-sample flow-matching error `-log p` is weighted by the GRPO group
advantage through a PPO-style clipped ratio against the `old` LoRA adapter. The
`old` adapter is also the EMA copy of the policy that the `awm_kl_coef`
velocity-space KL pulls toward.

## Registration

- Loss: `register_diffusion_loss("awm")` → `AWMLoss` in
  [`diffusion_algos.py`](../../verl_omni/trainer/diffusion/diffusion_algos.py).
- Trainer and engine: `algorithm.trainer_type=direct_preference` with
  `algorithm.sample_source=online` on `diffusion_nft_model`, the forward-process
  path [DGPO](dgpo.md) uses; the SD3.5 AWM adapters subclass the DGPO ones.

## Configuration

- `algorithm.train_timestep_range="[0,7]"`, `algorithm.train_timestep_count=4`,
  `algorithm.old_policy_decay_schedule=linear_to_0_3` (the paper's
  `min(0.001 n, 0.3)` rate), `algorithm.old_policy_update_interval=1`.
- `actor_rollout_ref.actor.diffusion_loss.{awm_clip_range=1e-4, awm_kl_coef=0.1,
  ref_kl_coef=0.0, adv_clip_max=5.0}`.

The {doc}`SD3.5-medium OCR recipe <../examples/awm_trainer>` covers the OCR
reward model, data preparation, launch flags and the meaning of each loss knob.
