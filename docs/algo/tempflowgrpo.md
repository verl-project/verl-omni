# TempFlow-GRPO

Last updated: 12/29/2026.

[TempFlow-GRPO](https://arxiv.org/abs/2508.04324) trains a flow model from the
reward of a finished image, but credits just **one stochastic transition**.
The [SD3.5-Medium recipe](../examples/tempflowgrpo_trainer.md) uses the V1
sync trainer, FSDP2, LoRA and a dedicated PickScore worker.

## Branching and credit

For each prompt the recipe starts four trajectories from different noise seeds.
Each seed gives six branches, for **24 images per prompt**. Denote the zero-based
denoising step by $k$ (step 0 is the noisiest end of the schedule).

1. Replay the same initial noise and deterministic ODE steps up to $k$ in each
   branch. The prefix is recomputed, not cached.
2. At $k$, take one stochastic SDE step with a different random draw per branch.
   Finish each image with deterministic ODE steps.
3. Score the image. Only the latent pair spanning $k$ and its timestep go into
   policy replay. The final image is not the target of the transition loss.

The rollout draws $k$ uniformly from the half-open `sde_window_range` **once
per initial seed**, not once per training round. All six branches in a group
use the same $k$. Different groups can draw different steps in one update,
but two independent draws can also coincide. Each draw gives a one-sample
estimate of the time average in Eq. 7.

The initial seed drives the latent generator. A separate CPU generator seeded
through NumPy's `SeedSequence` draws the window, so drawing $k$ neither reuses
nor advances the latent random stream. Each branch keeps its own SDE generator.
The trainer assigns seeds by prompt position. Once assigned, reordering or
packing requests does not change the draws. Grouped training takes precedence
over the round-wide `sde_window_seed` setting.

## Advantage and loss

A group is identified by the prompt UID, initial seed and recorded
timestep, not by adjacent rows. Within each group the advantage is the reward
minus its mean, divided by its population standard deviation plus $10^{-4}$.
`algorithm.global_std` and `algorithm.norm_adv_by_std_in_grpo` do not apply.
Singletons and constant groups get zero advantage. V1 excludes padded rows from
these statistics. They add nothing to the policy loss or KL but stay in both
averaging denominators. The recipe sizes batches to avoid padding.

Let $t_j$ be the actual shifted scheduler time, $S$ the eligible step indices,
and $a$ the configured noise level. The transition standard deviation and
policy multiplier are

$$
s_j = a\sqrt{\frac{t_j}{1-t_j}}\sqrt{|t_{j+1}-t_j|},\qquad
w_k = \frac{s_k}{|S|^{-1}\sum_{j\in S}s_j}.
$$

At $t_0=1$ the scheduler uses $1-t_1$ in the denominator to avoid a singularity.
The weights average to one over **eligible steps**, not over the particular
steps drawn in a minibatch. A row's weight depends only on its recorded step.

For likelihood ratio $r$ and advantage $A$, the minimized policy term is

$$
-\operatorname{mean}\left[w_k\min\left(rA,
\operatorname{clip}(r,1-\epsilon,1+\epsilon)A\right)\right].
$$

The SD3 adapter combines $w_k$ with any rollout correction on a shallow copy of
each minibatch. Flow-GRPO applies this multiplier after clipping. The original
correction stays unchanged across PPO epochs. The reference KL is **not**
weighted. It uses the squared difference of transition means divided by
$2s_k^2$ (Eq. 6), with the LoRA adapter disabled for the reference. As in the
repository's Flow-GRPO implementation, log probabilities and KL are averaged
over latent elements and advantages are clipped before the PPO surrogate.

## Configuration

```yaml
algorithm:
  trainer_type: policy_gradient
actor_rollout_ref:
  model:
    algorithm: tempflow_grpo
  rollout:
    n: 24
    seed_group_size: 6
    seed: 42
    pipeline:
      num_inference_steps: 10
    algo:
      sde_type: sde
      noise_level: 0.8
      sde_window_size: 1
      sde_window_range: [0, 10]
trainer:
  use_v1: true
  v1:
    trainer_mode: sync
    sampler:
      drop_incomplete_groups: true
```

The model algorithm selects both the loss and the advantage estimator.
`algorithm.adv_estimator=flow_grpo` with `algorithm.global_std=false` normalizes by
prompt instead of by seed group, the prompt group of Section 4.3.
`seed_group_size` must divide `n` and be at least two. Grouped training requires V1
sync, positive noise and a one-step window. Set the noise level, SDE type, window
size and bounds, and step count on `rollout`; `model` inherits them for replay.
Conflicting overrides fail at startup. Validation uses its own schedule and one
ungrouped ODE sample per prompt. This recipe uses the diffusers FSDP engine, not
VeOmni.
