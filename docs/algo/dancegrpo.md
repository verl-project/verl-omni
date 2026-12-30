# DanceGRPO

Last updated: 12/18/2026.

DanceGRPO extends [Flow-GRPO](flowgrpo.md) with a score-based SDE step
formulation for improved numerical stability during rollout sampling. The policy
loss and the group-relative advantage are Flow-GRPO's; what changes is the
rollout sampler, selected through `sde_type=dance_sde` and its window settings.

## Registration

- Loss: `register_diffusion_loss("dance_grpo")` → `FlowGRPOLoss`, the same
  clipped policy objective Flow-GRPO registers; advantage:
  `register_diffusion_adv_est(DiffusionAdvantageEstimator.DANCE_GRPO)` →
  `compute_flow_grpo_outcome_advantage`. Both are in
  [`diffusion_algos.py`](../../verl_omni/trainer/diffusion/diffusion_algos.py).

## Configuration

The recipe cascades `dance_grpo` through `algorithm.adv_estimator`,
`actor_rollout_ref.model.algorithm` and
`actor_rollout_ref.actor.diffusion_loss.loss_mode`, and sets
`actor_rollout_ref.rollout.algo.{sde_type=dance_sde, noise_level=1.2,
sde_window_size=2, sde_window_range="[0,5]"}` with
`actor_rollout_ref.rollout.val_kwargs.algo.noise_level=0.0` (validation on the
ODE path).

The {doc}`Wan2.2-TI2V-5B text-to-video recipe <../examples/dancegrpo_trainer>` covers
prompt preparation, the HPSv3 reward and the V1 launchers; the
{doc}`FLUX.1-dev NPU page <../examples/flux1/dancegrpo_trainer_flux1>` applies the same algorithm to text-to-image.
