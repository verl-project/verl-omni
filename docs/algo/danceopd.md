# DanceOPD

Last updated: 12/28/2026.

DanceOPD ([paper](https://arxiv.org/abs/2606.27377),
[code](https://github.com/worldbench/DanceOPD)) distills several single-task
teachers into one flow-matching student. It runs on the teacher runtime of
[DiffusionOPD](diffusion_opd.md) and changes what one optimizer step trains:

- **One route.** The step draws a task by weight and fills its whole batch from
  it, so one teacher gives every target.
- **One state per image**, drawn near the clean end of the student's rollout.
- **Velocity MSE** at that state, with the same weight for every step.
  `distill_kl` is the same error times `dt²/2`.

## Registration

- Loss: `register_diffusion_loss("distill_fm_mse")` → `DistillFlowMatchingMSELoss`
  in [`diffusion_algos.py`](../../verl_omni/trainer/diffusion/diffusion_algos.py).
  It recovers the velocity error from the transition means that the teacher
  runtime already returns, which requires noise-free steps.
- Routes: `RouteSampler` in
  [`route_sampler.py`](../../examples/danceopd_trainer/sd35/route_sampler.py),
  loaded through `data.sampler`.

## Configuration

- `actor_rollout_ref.actor.diffusion_loss.loss_mode=distill_fm_mse` and
  `actor_rollout_ref.rollout.algo.noise_level=0.0`.
- `actor_rollout_ref.rollout.algo.{sde_window_size=1, sde_window_range="[5,9]"}`:
  each image draws one of steps 5 to 8 of a 10-step rollout. Use `[N//2,N-1]` for
  `N>=3` steps. Images share one draw if `sde_window_seed` is set, which
  `trainer.determinism.enable=true` does.
- `"+data.sampler.sampler_kwargs.weights={flow_grpo/ocr: 2, flow_grpo/pickscore: 1}"`:
  how often each route (a `data_source` value) is drawn. A route left out is
  never drawn; without weights all routes are drawn equally often.
- One route per optimizer step needs `trainer.v1.trainer_mode=sync` and
  `trainer.v1.sampler.drop_incomplete_groups=false`. Otherwise a step can mix
  routes; each row still goes to its own teacher.
- A new route for every optimizer step also needs
  `actor_rollout_ref.actor.ppo_epochs=1` and
  `actor_rollout_ref.actor.ppo_mini_batch_size` equal to `data.train_batch_size`.

## Differences from the reference implementation

- Images draw their state uniformly from the window above; the reference draws
  it from Beta(5, 2) over the whole rollout.
- The recipe trains the student at CFG 4.5, like the DiffusionOPD recipe; the
  reference trains it without guidance.

The {doc}`SD3.5-Medium recipe <../examples/danceopd_trainer>` covers data,
teachers and launch commands.
